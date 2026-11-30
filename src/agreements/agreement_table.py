"""The agreement table of the annotations: crowdworkers among themselves, and the LLM against the
gold labels of the crowd, on the 250-tweet sample of every dimension.

Human side: Krippendorff's alpha and the mean majority-vote agreement of the crowd labels. Gold
labels: MACE on the crowd labels; for the moral foundations in two rounds (round 1 finds the
workers with low competence, round 2 leaves them and the low-confidence answers out). LLM side:
F1 and Krippendorff's alpha of the LLM labels against the gold labels.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Callable

import numpy as np
from omegaconf import DictConfig
import pandas as pd

from src.agreements.aggregation import Annotations, annotations_by_item, mace, majority_vote
from src.agreements.metrics import (alpha_two_coders, f1_binary, krippendorff_alpha_nominal,
                                    macro_f1_binary, macro_f1_multiclass)
from src.utils.paths import resolve_path

CAP_TOPICS = {
    1: "Macroeconomics", 2: "Civil_Rights", 3: "Health", 4: "Agriculture", 5: "Labor",
    6: "Education", 7: "Environment", 8: "Energy", 9: "Immigration", 10: "Transportation",
    11: "Law_and_Crime", 12: "Social_Welfare", 13: "Housing", 14: "Domestic_Commerce",
    15: "Defense", 16: "Technology", 17: "Foreign_Trade", 18: "International_Affairs",
    19: "Government_Operations", 20: "Public_Lands", 21: "Culture", 99: "99_Other",
}
AUTHOR_LABELS = {"Author_Themselves": "Author", "Author_InGroup": "Author"}
ROLES = ("hero", "villain", "victim")
MORAL_NAMES = {"purity": "Purity (sanctity)"}  # the paper calls this foundation sanctity
COLUMNS = ["dimension", "llm", "human_alpha", "mv_agreement", "llm_f1", "llm_alpha", "items"]


def compute_agreement(full_cfg: DictConfig):
    """Compute the agreement table and write it to <output_path>/agreement_table.csv."""
    cfg = full_cfg.agreement
    input_dir = resolve_path(cfg.input_path)

    setting = setting_rows(cfg, input_dir)
    presence, actors = character_rows(cfg, input_dir)
    moral = moral_rows(cfg, input_dir)
    table = pd.DataFrame(
        setting
        + [_mean_row("Characters overall", "Grok", actors), _mean_row("Moral foundations overall", "Gemini", moral)]
        + presence + actors + moral,
        columns=COLUMNS,
    )

    output_dir = resolve_path(cfg.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "agreement_table.csv", index=False, lineterminator="\n")
    print(_format(table))
    print(f"-> {output_dir / 'agreement_table.csv'}")


def setting_rows(cfg: DictConfig, input_dir: Path) -> list[dict]:
    """Setting: CAP topic of the tweet, 22 labels."""
    files = cfg.files.setting
    annotations = annotations_by_item(_read_csv(input_dir / files.human), "cap_topic")
    gold, _ = mace(annotations, **cfg.mace)
    llm = {item: CAP_TOPICS[int(code)] for item, code in _llm_runs(input_dir / files.llm).items()}
    return [_row("Setting (CAP topic)", files.llm_name, annotations, gold, llm, macro_f1_multiclass)]


def character_rows(cfg: DictConfig, input_dir: Path) -> tuple[list[dict], list[dict]]:
    """Characters, step 1 (is the role present) and step 2 (which actor, which role in focus)."""
    files, options = cfg.files.character, cfg.character
    presence_f1 = {"positive": _presence_f1, "macro": _presence_macro_f1}[options.presence_f1]

    presence_df = _read_csv(input_dir / files.presence_human)
    presence_llm = _read_csv(input_dir / files.presence_llm).set_index("item_id")
    presence = []
    for role in ROLES:
        annotations = annotations_by_item(presence_df, f"{role}_present")
        gold, _ = mace(annotations, **cfg.mace)
        llm = presence_llm[f"grok_{role}_present"].to_dict()
        presence.append(_row(f"{role.capitalize()} (presence)", files.llm_name, annotations, gold, llm, presence_f1))

    # Gold labels come from the original categories; the scores optionally merge the two Author labels.
    relabel = AUTHOR_LABELS if options.merge_author_labels else {}
    actor_df = _read_csv(input_dir / files.actor_human)
    actor_llm = _read_csv(input_dir / files.actor_llm).set_index("item_id")
    actors = []
    for role in (*ROLES, "focus"):
        annotations = annotations_by_item(actor_df, role)
        gold, _ = mace(annotations, **cfg.mace)
        annotations = {i: {w: relabel.get(l, l) for w, l in anns.items()} for i, anns in annotations.items()}
        gold = {i: relabel.get(l, l) for i, l in gold.items()}
        llm = {i: relabel.get(l, l) for i, l in actor_llm[f"grok_{role}"].items()}
        if options.missing_predictions == "none":  # Grok found no character in these tweets
            llm = {**{i: "None" for i in gold}, **llm}
        name = "Focus" if role == "focus" else f"{role.capitalize()} (actor)"
        actors.append(_row(name, files.llm_name, annotations, gold, llm, macro_f1_multiclass))
    return presence, actors


def moral_rows(cfg: DictConfig, input_dir: Path) -> list[dict]:
    """Moral foundations: virtue and vice of each foundation, one crowd batch per foundation."""
    files, options = cfg.files.moral, cfg.moral
    llm = _llm_runs(input_dir / files.llm)  # tweet id -> {label: 0/1}
    rows = []
    for batch in files.human:
        df = _read_csv(input_dir / batch.file)
        # Round 1: workers whose MACE competence, averaged over the two labels, is below the threshold
        competence = defaultdict(list)
        for label in batch.labels:
            for worker, c in mace(annotations_by_item(df, label), **cfg.mace)[1].items():
                competence[worker].append(c)
        dropped = sorted(w for w, cs in competence.items() if np.mean(cs) < options.trust_threshold)
        print(f"{batch.file}: round 1 drops {len(dropped)} worker(s) {dropped}")
        # Round 2: without these workers and without low-confidence answers
        for label in batch.labels:
            annotations = annotations_by_item(df, label, exclude_workers=dropped,
                                              min_confidence=options.min_confidence)
            gold, _ = mace(annotations, **cfg.mace)
            predicted = {item: str(labels[label]) for item, labels in llm.items()}
            name = MORAL_NAMES.get(label, label.capitalize())
            rows.append(_row(name, files.llm_name, annotations, gold, predicted, _moral_f1))
    return rows


def _row(dimension: str, llm_name: str, annotations: Annotations, gold: dict[str, str],
         llm: dict[str, str], f1_score: Callable[[list, list], float]) -> dict:
    """Human scores of the crowd labels and the LLM scores against the gold labels."""
    common = sorted(set(gold) & set(llm))
    gold_labels, llm_labels = [gold[i] for i in common], [llm[i] for i in common]
    return {
        "dimension": dimension,
        "llm": llm_name,
        "human_alpha": krippendorff_alpha_nominal([list(anns.values()) for anns in annotations.values()]),
        "mv_agreement": float(np.mean([share for _, share in majority_vote(annotations).values()])),
        "llm_f1": f1_score(gold_labels, llm_labels),
        "llm_alpha": alpha_two_coders(dict(zip(common, gold_labels)), dict(zip(common, llm_labels))),
        "items": len(common),
    }


def _presence_f1(gold: list[str], pred: list[str]) -> float:
    """F1 of "Yes" (as in the paper)."""
    return f1_binary(_yes(gold), _yes(pred))


def _presence_macro_f1(gold: list[str], pred: list[str]) -> float:
    """F1 averaged over "Yes" and "No"."""
    return macro_f1_binary(_yes(gold), _yes(pred))


def _moral_f1(gold: list[str], pred: list[str]) -> float:
    """F1 averaged over 1 (appeals to the foundation) and 0."""
    return macro_f1_binary([int(g) for g in gold], [int(p) for p in pred])


def _yes(labels: list[str]) -> list[int]:
    """1 for "Yes", 0 for "No"."""
    return [int(label == "Yes") for label in labels]


def _mean_row(dimension: str, llm_name: str, rows: list[dict]) -> dict:
    """Unweighted mean of the scores of the given rows."""
    scores = ["human_alpha", "mv_agreement", "llm_f1", "llm_alpha"]
    return {"dimension": dimension, "llm": llm_name,
            **{s: float(np.mean([r[s] for r in rows])) for s in scores}, "items": None}


def _read_csv(path: Path) -> pd.DataFrame:
    """All cells as strings, so ids and labels stay exactly as in the file."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _llm_runs(path: Path) -> dict:
    """LLM labels per tweet id: the majority over the runs (a single run in the released files).
    A run is a label, or a dict of labels (moral foundations)."""
    labels = {}
    for item, entry in json.loads(path.read_text(encoding="utf-8")).items():
        runs = entry["runs"]
        if isinstance(runs[0], dict):
            labels[item] = {k: Counter(r[k] for r in runs).most_common(1)[0][0] for k in runs[0]}
        else:
            labels[item] = Counter(runs).most_common(1)[0][0]
    return labels


def _format(table: pd.DataFrame) -> str:
    lines = [f"{'Dimension':27s} {'LLM':7s} {'Human a':>8s} {'MV agr.':>8s} {'LLM F1':>8s} {'LLM a':>8s} {'Items':>6s}"]
    for r in table.itertuples(index=False):
        items = "" if pd.isna(r.items) else f"{int(r.items):6d}"
        lines.append(f"{r.dimension:27s} {r.llm:7s} {r.human_alpha:8.3f} {r.mv_agreement:8.3f} "
                     f"{r.llm_f1:8.3f} {r.llm_alpha:8.3f} {items:>6s}")
    return "\n".join(lines)
