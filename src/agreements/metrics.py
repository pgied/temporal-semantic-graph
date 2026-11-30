"""Agreement metrics as in the annotation code of the paper (semantic_network:
mturk/iaa_agg/metrics.py and mturk/generate_annotation_table.py): Krippendorff's alpha for nominal
labels and F1 scores."""
from collections import Counter

import numpy as np


def krippendorff_alpha_nominal(units: list[list]) -> float:
    """Krippendorff's alpha for nominal labels.

    units: the labels of every item, any number per item; None is skipped. Items with fewer than
    two labels cannot be compared and do not count. NaN if there are fewer than two categories or
    no comparable item, 1.0 if no disagreement is expected by chance.
    """
    units = [[label for label in unit if label is not None] for unit in units]
    comparable = [unit for unit in units if len(unit) >= 2]
    categories = sorted({label for unit in units for label in unit})
    if len(categories) < 2 or not comparable:
        return float("nan")
    index = {label: i for i, label in enumerate(categories)}

    # Coincidence matrix: every ordered pair of labels within an item, weighted by 1 / (m - 1).
    coincidences = np.zeros((len(categories), len(categories)))
    for unit in comparable:
        counts = Counter(unit)
        for c, n_c in counts.items():
            for k, n_k in counts.items():
                pairs = n_c * (n_c - 1) if c == k else n_c * n_k
                coincidences[index[c], index[k]] += pairs / (len(unit) - 1)

    totals = coincidences.sum(axis=1)                        # pairable values per category
    n = totals.sum()
    observed = coincidences.sum() - np.trace(coincidences)   # disagreeing pairs
    expected = (n * n - (totals ** 2).sum()) / (n - 1)       # disagreeing pairs expected by chance
    if expected == 0:
        return 1.0
    return float(1 - observed / expected)


def alpha_two_coders(labels_a: dict, labels_b: dict) -> float:
    """Krippendorff's alpha between two sets of labels, for example an LLM and the gold labels,
    on the items both have (NaN for fewer than two)."""
    common = sorted(set(labels_a) & set(labels_b))
    if len(common) < 2:
        return float("nan")
    return krippendorff_alpha_nominal([[labels_a[i], labels_b[i]] for i in common])


def f1_binary(gold: list[int], pred: list[int]) -> float:
    """F1 of class 1 for binary 0/1 labels."""
    return _class_f1(gold, pred, 1)


def macro_f1_binary(gold: list[int], pred: list[int]) -> float:
    """Macro F1 for binary 0/1 labels: the mean F1 of class 1 and class 0."""
    if not gold:
        return 0.0
    return (_class_f1(gold, pred, 1) + _class_f1(gold, pred, 0)) / 2


def macro_f1_multiclass(gold: list, pred: list) -> float:
    """Macro F1 over the classes of the gold labels. A predicted class that never occurs in the
    gold labels only counts as an error, not as a class of its own."""
    classes = sorted(set(gold))
    if not classes:
        return 0.0
    return float(np.mean([_class_f1(gold, pred, c) for c in classes]))


def _class_f1(gold: list, pred: list, label) -> float:
    """F1 of one class: the harmonic mean of its precision and recall (0 if both are 0)."""
    tp = sum(g == label and p == label for g, p in zip(gold, pred))
    fp = sum(g != label and p == label for g, p in zip(gold, pred))
    fn = sum(g == label and p != label for g, p in zip(gold, pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0
