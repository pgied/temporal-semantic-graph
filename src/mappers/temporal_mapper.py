"""Mapper with time as the lens that keeps track of the time window behind every node.

tdamapper's MapperAlgorithm returns nodes and edges, but not the cover set (time window) in which a
node was clustered. `temporal_mapper` runs the same steps as `tdamapper.core.mapper_graph`
(tda-mapper 0.6.0) with the same cover, so nodes, node ids and edges are identical, and in addition
records the window of every node.
"""
from dataclasses import dataclass

import numpy as np
from tdamapper.cover import CubicalCover


@dataclass
class TimeWindow:
    start: float     # lens value where the window starts
    end: float       # lens value where the window ends
    ids: list[int]   # all points in the window, including those HDBSCAN marked as noise


@dataclass
class TemporalMapperGraph:
    nodes: dict[int, list[int]]   # node id -> point indices (ascending)
    node_window: dict[int, int]   # node id -> index into windows
    windows: list[TimeWindow]     # sorted by time
    edges: list[tuple[int, int]]  # (node in the earlier window, node in the later window)


def temporal_mapper(X: np.ndarray, lens: np.ndarray, clustering, n_intervals: int,
                    overlap_frac: float) -> TemporalMapperGraph:
    """Mapper graph of X with a cubical cover of the 1-D lens (shape (n, 1))."""
    cover = CubicalCover(n_intervals=n_intervals, overlap_frac=overlap_frac)
    window_of = _CubicalWindows(lens, n_intervals, overlap_frac)

    point_labels = [[] for _ in range(len(X))]
    label_set = {}
    windows = []
    covered = np.zeros(len(X), dtype=bool)
    first_uncovered = 0
    max_lbl = 0
    for set_idx, local_ids in enumerate(cover.apply(lens)):
        # The cover opens each set at the first point (in data order) that no earlier set contains.
        while covered[first_uncovered]:
            first_uncovered += 1
        start, end = window_of(first_uncovered)
        _check_window(lens[local_ids, 0], start, end, first_uncovered in local_ids)
        covered[local_ids] = True
        windows.append(TimeWindow(start, end, list(local_ids)))

        # From here on the same as tdamapper.core.mapper_labels.
        local_lbls = clustering.fit(X[local_ids]).labels_
        max_local_lbl = 0
        for local_id, local_lbl in zip(local_ids, local_lbls):
            if local_lbl >= 0:
                point_labels[local_id].append(int(max_lbl + local_lbl))
                label_set[int(max_lbl + local_lbl)] = set_idx
            if local_lbl > max_local_lbl:
                max_local_lbl = local_lbl
        max_lbl += max_local_lbl + 1

    nodes = {}
    edges = set()
    for point, lbls in enumerate(point_labels):
        for lbl in lbls:
            nodes.setdefault(lbl, []).append(point)
        edges.update((a, b) for i, a in enumerate(lbls) for b in lbls[i + 1:])

    order = sorted(range(len(windows)), key=lambda i: windows[i].start)
    rank = {set_idx: r for r, set_idx in enumerate(order)}
    node_window = {lbl: rank[label_set[lbl]] for lbl in nodes}
    edges = sorted((a, b) if (node_window[a], a) < (node_window[b], b) else (b, a) for a, b in edges)

    return TemporalMapperGraph(
        nodes=dict(sorted(nodes.items(), key=lambda kv: (node_window[kv[0]], kv[0]))),
        node_window=node_window,
        windows=[windows[i] for i in order],
        edges=edges,
    )


class _CubicalWindows:
    """Window of the set that tdamapper's CubicalCover opens at a given point.

    Same arithmetic as tdamapper.proximity.CubicalProximity: the lens range is cut into
    n_intervals intervals, and the window is centred on the interval of the point and is
    2 * radius intervals wide (radius = 1 / (2 - 2 * overlap_frac)).
    """
    def __init__(self, lens: np.ndarray, n_intervals: int, overlap_frac: float):
        self.lens = lens[:, 0]
        self.n = n_intervals
        self.minimum = self.lens.min()
        self.delta = max(np.finfo(np.float64).eps, self.lens.max() - self.minimum)
        self.radius = 1.0 / (2.0 - 2.0 * overlap_frac)

    def __call__(self, point: int) -> tuple[float, float]:
        center = np.floor(self.n * (self.lens[point] - self.minimum) / self.delta) + 0.5
        return (float(self.minimum + self.delta * (center - self.radius) / self.n),
                float(self.minimum + self.delta * (center + self.radius) / self.n))


def _check_window(values: np.ndarray, start: float, end: float, contains_first: bool):
    tol = 1e-9 * (end - start)
    if not contains_first or values.min() < start - tol or values.max() > end + tol:
        raise RuntimeError("The computed time window does not match the cover set. "
                           "temporal_mapper follows CubicalCover of tda-mapper 0.6.0; "
                           "a newer version may build the cover differently.")
