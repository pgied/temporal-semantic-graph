from collections import Counter
import json
from pathlib import Path
import warnings

import numpy as np
from omegaconf import DictConfig, OmegaConf
import pandas as pd

from src.mappers import mapper_utils
from src.mappers.temporal_mapper import TemporalMapperGraph, temporal_mapper
from src.utils.paths import resolve_path


def create_mapper_graph(full_cfg: DictConfig):
    """Build the Mapper graph and write it twice: simple (nodes and edges) and extended."""
    mapper_cfg = full_cfg.mapper
    output_dir = resolve_path(mapper_cfg.output_path)
    id_column = mapper_cfg.id_column
    created_at_column = mapper_cfg.created_at_column
    topic_column = mapper_cfg.topic_column
    node_items = OmegaConf.to_container(mapper_cfg.node_items)  # output name -> column

    columns = list(dict.fromkeys([id_column, created_at_column, topic_column, *node_items.values()]))
    X, df = mapper_utils.load_embeddings(resolve_path(mapper_cfg.input_path), columns)
    lens = mapper_utils.get_time_lens(df[created_at_column])

    if not np.isfinite(X).all():
        raise ValueError(f"{(~np.isfinite(X)).any(axis=1).sum()} embeddings contain NaN or inf")
    with warnings.catch_warnings():
        # NumPy's Accelerate BLAS on Apple Silicon raises "divide by zero / overflow / invalid value
        # encountered in matmul" for any matmul, even on finite inputs, with correct results. The
        # cosine distances of HDBSCAN trigger it in every window. Real NaN/inf is caught above.
        warnings.filterwarnings("ignore", message=r".* encountered in matmul", category=RuntimeWarning)
        graph = temporal_mapper(X, lens.values, mapper_utils.get_clusterer(mapper_cfg),
                                **mapper_utils.get_cover_params(mapper_cfg))

    # The tweets of every node in time order (ties by id), the same in both files.
    ids = df[id_column].astype(str).to_numpy()
    rank = np.argsort(np.lexsort((ids.astype(str), lens.values[:, 0])))
    nodes = {node: sorted(points, key=rank.__getitem__) for node, points in graph.nodes.items()}

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(simple_graph(nodes, graph.edges, ids), output_dir / 'mapper_graph.json')
    _write_json(extended_graph(nodes, graph, df, lens, ids, topic_column, node_items),
                output_dir / 'mapper_graph_extended.json')
    print(f"{len(nodes)} nodes, {len(graph.edges)} edges -> {output_dir}")


def simple_graph(nodes: dict[int, list[int]], edges: list[tuple[int, int]], ids: np.ndarray) -> dict:
    """Only the structure: the tweet ids of every node, and the edges."""
    return {
        'nodes': {node: ids[points].tolist() for node, points in nodes.items()},
        'edges': edges,
    }


def extended_graph(nodes: dict[int, list[int]], graph: TemporalMapperGraph, df: pd.DataFrame,
                   lens: mapper_utils.TimeLens, ids: np.ndarray, topic_column: str,
                   node_items: dict[str, str]) -> dict:
    """The simple graph with more information per node:

        ids        tweet ids, as in the simple graph
        time_span  start and end (UTC) of the time window the node was clustered in
        items      the node_items fields of every tweet
        topics     per topic: count in the node, in the node's time window, and in all tweets
    """
    items = df[list(node_items.values())].set_axis(list(node_items), axis=1).to_dict("records")
    topics = df[topic_column].to_numpy()
    topics_overall = Counter(topics.tolist())
    topics_per_window = [Counter(topics[w.ids].tolist()) for w in graph.windows]

    extended_nodes = {}
    for node, points in nodes.items():
        w = graph.node_window[node]
        window = graph.windows[w]
        extended_nodes[node] = {
            'ids': ids[points].tolist(),
            'time_span': [lens.to_datetime(window.start).isoformat(),
                          lens.to_datetime(window.end).isoformat()],
            'items': [items[i] for i in points],
            'topics': {
                str(topic): {
                    'count': count,
                    'total_in_time_range': topics_per_window[w][topic],
                    'overall': topics_overall[topic],
                }
                for topic, count in Counter(topics[points].tolist()).most_common()
            },
        }

    return {'nodes': extended_nodes, 'edges': graph.edges}


def _write_json(obj: dict, path: Path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=4, default=_to_json)


def _to_json(value):
    """json.dump fallback for the numpy and pandas values in the items."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")
