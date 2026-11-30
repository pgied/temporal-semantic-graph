"""Aggregation of crowd labels as in the annotation code of the paper (semantic_network:
mturk/iaa_agg/aggregation.py): majority vote and MACE."""
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

Annotations = dict[str, dict[str, str]]  # tweet id -> worker -> label

CONFIDENCE_RANK = {"low": 1, "medium": 2, "high": 3}


def annotations_by_item(df: pd.DataFrame, column: str, exclude_workers=frozenset(),
                        min_confidence: str | None = None) -> Annotations:
    """The labels of one column of an annotation file, by tweet and worker.

    Empty labels are skipped (a character role the worker was not asked about), as are the rows of
    excluded workers and rows below min_confidence. If a worker labelled a tweet twice (the moral
    batches were collected in two rounds), the later label is kept, as in the original code.
    """
    if "round" in df.columns:
        df = df.sort_values("round", kind="stable")
    keep = ~df["worker"].isin(exclude_workers) & (df[column] != "")
    if min_confidence:
        keep &= df["confidence"].map(CONFIDENCE_RANK) >= CONFIDENCE_RANK[min_confidence]
    annotations = defaultdict(dict)
    for item, worker, label in df.loc[keep, ["id", "worker", column]].itertuples(index=False):
        annotations[item][worker] = label
    return dict(annotations)


def majority_vote(annotations: Annotations) -> dict[str, tuple[str, float]]:
    """Per tweet the most frequent label and the share of workers who chose it.
    On a tie, the label that came first wins."""
    votes = {}
    for item, labels in annotations.items():
        label, count = Counter(labels.values()).most_common(1)[0]
        votes[item] = (label, count / len(labels))
    return votes


def mace(annotations: Annotations, max_iter: int = 50, tol: float = 1e-5,
         smoothing: float = 0.01) -> tuple[dict[str, str], dict[str, float]]:
    """MACE (Hovy et al., 2013): for every label, a worker either knew the true label of the tweet
    (with probability competence) or picked one from their own spam distribution.

    Expectation maximisation, started with a competence of 0.8 and uniform spam distributions for
    every worker. Returns the most likely true label of every tweet and the competence of every
    worker.
    """
    items = sorted(annotations)
    labels = sorted({label for by_worker in annotations.values() for label in by_worker.values()})
    workers = sorted({worker for by_worker in annotations.values() for worker in by_worker})
    label_index = {label: i for i, label in enumerate(labels)}
    worker_index = {worker: i for i, worker in enumerate(workers)}

    # One entry per annotation: the tweet, the worker and the label, as indices
    item_idx, worker_idx, label_idx = map(np.array, zip(*[
        (i, worker_index[worker], label_index[label])
        for i, item in enumerate(items) for worker, label in annotations[item].items()
    ]))
    n_items, n_workers, n_labels = len(items), len(workers), len(labels)
    annotation = np.arange(len(item_idx))

    competence = np.full(n_workers, 0.8)
    spam = np.full((n_workers, n_labels), 1 / n_labels)
    posterior = np.zeros((n_items, n_labels))           # P(true label) per tweet, from the vote shares
    np.add.at(posterior, (item_idx, label_idx), 1)
    posterior /= posterior.sum(axis=1, keepdims=True)

    for _ in range(max_iter):
        # E-step: P(observed label | true label j) for every annotation and j, combined per tweet
        p_spam = (1 - competence[worker_idx]) * spam[worker_idx, label_idx]
        likelihood = np.repeat(p_spam[:, None], n_labels, axis=1)
        likelihood[annotation, label_idx] += competence[worker_idx]
        log_posterior = np.zeros((n_items, n_labels))
        np.add.at(log_posterior, item_idx, np.log(likelihood + 1e-30))
        new_posterior = np.exp(log_posterior - log_posterior.max(axis=1, keepdims=True))
        new_posterior /= new_posterior.sum(axis=1, keepdims=True)

        # Did the worker know the label or spam it?
        p_know = competence[worker_idx] * new_posterior[item_idx, label_idx]
        total = p_know + p_spam + 1e-30
        knew, spammed = p_know / total, p_spam / total

        # M-step: competence = share of known labels; spam distribution = smoothed spam counts
        known = np.bincount(worker_idx, weights=knew, minlength=n_workers)
        given = np.bincount(worker_idx, minlength=n_workers)
        new_competence = np.clip(known / (given + 1e-30), 0.01, 0.99)
        spam_counts = np.full((n_workers, n_labels), smoothing)
        np.add.at(spam_counts, (worker_idx, label_idx), spammed)
        spam = spam_counts / spam_counts.sum(axis=1, keepdims=True)

        change = max(np.abs(new_competence - competence).max(), np.abs(new_posterior - posterior).max())
        competence, posterior = new_competence, new_posterior
        if change < tol:
            break

    gold = {item: labels[i] for item, i in zip(items, posterior.argmax(axis=1))}
    return gold, dict(zip(workers, competence.tolist()))
