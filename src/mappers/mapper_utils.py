from dataclasses import dataclass
from pathlib import Path

import numpy as np
from omegaconf import DictConfig
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
from sklearn.cluster import HDBSCAN


def get_clusterer(mapper_cfg: DictConfig):
    if mapper_cfg.clusterer.to_use == 'hdbscan':
        clust = HDBSCAN(
            min_samples=mapper_cfg.clusterer.hdbscan.min_samples,
            min_cluster_size=mapper_cfg.clusterer.hdbscan.min_cluster_size,
            n_jobs=mapper_cfg.clusterer.hdbscan.n_jobs,
            metric=mapper_cfg.clusterer.hdbscan.metric,
            cluster_selection_method="eom"
        )

        if "cluster_selection_epsilon" in mapper_cfg.clusterer.hdbscan:
            clust.cluster_selection_epsilon=mapper_cfg.clusterer.hdbscan.cluster_selection_epsilon

    else:
        raise ValueError('Unsupported clusterer type')

    min_required = max(
        mapper_cfg.clusterer.hdbscan.min_samples or 1,
        mapper_cfg.clusterer.hdbscan.min_cluster_size or 1,
    )
    return _SafeClusterer(clust, min_samples_required=min_required)


def get_cover_params(mapper_cfg: DictConfig) -> dict:
    """Parameters of the cubical cover over the time lens (see temporal_mapper)."""
    if mapper_cfg.cover.to_use != 'proximity_cubical_cover':
        raise ValueError(f'Unsupported cover type: {mapper_cfg.cover.to_use}')
    params = mapper_cfg.cover.proximity_cubical_cover
    return {"n_intervals": params.n_intervals, "overlap_frac": params.overlap_frac}


def load_embeddings(input_path: str | Path, columns: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    """Embedding matrix (one row per tweet) and the given columns of the embeddings dataset.

    Rows keep the order in which the dataset is read. The order matters: the cover opens its time
    windows in this order (see temporal_mapper).
    """
    dataset = ds.dataset(input_path, format='parquet', partitioning='hive')
    scanner = dataset.scanner(columns=["embedding", *columns], batch_size=10000)
    table = pa.Table.from_batches(scanner.to_batches())

    X = np.stack(table.column("embedding").to_numpy(zero_copy_only=False))
    df = table.drop_columns(["embedding"]).to_pandas()
    print(X.shape)
    return X, df


@dataclass
class TimeLens:
    """Tweet times as the Mapper lens: POSIX seconds (UTC), scaled to [0, 1]."""
    values: np.ndarray  # shape (n, 1)
    t_min: float        # POSIX seconds of the earliest tweet
    t_max: float        # POSIX seconds of the latest tweet

    def to_datetime(self, value: float) -> pd.Timestamp:
        """UTC time of a lens value."""
        seconds = self.t_min + value * (self.t_max - self.t_min)
        return pd.Timestamp(seconds, unit="s", tz="UTC").round("us")


def get_time_lens(times: pd.Series) -> TimeLens:
    seconds = pd.to_datetime(times, utc=True).dt.as_unit("ns").astype("int64").to_numpy() / 1e9
    t_min, t_max = seconds.min(), seconds.max()
    return TimeLens(((seconds - t_min) / (t_max - t_min)).reshape(-1, 1), t_min, t_max)


class _SafeClusterer:
    """Wraps a clusterer so bins with fewer samples than required return a single cluster.

    tdamapper calls clustering.fit(X).labels_, so we intercept fit() and expose labels_.
    """
    def __init__(self, clusterer, min_samples_required=2):
        self._clust = clusterer
        self._min = min_samples_required
        self.labels_ = None

    def fit(self, X):
        if len(X) < self._min:
            self.labels_ = np.zeros(len(X), dtype=int)
            return self
        self._clust.fit(X)
        self.labels_ = self._clust.labels_
        return self

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_

    def __getattr__(self, name):
        return getattr(self._clust, name)
