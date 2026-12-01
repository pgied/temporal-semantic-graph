import shutil

from omegaconf import DictConfig, OmegaConf
import pyarrow as pa
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm

from src.data.loader import load_decompositions_df, to_created_at_day
from src.utils import device_manager
from src.utils.paths import resolve_path


def encode_documents(full_cfg: DictConfig):
    device = device_manager.get_device()
    if device == "mps":
        # The model's token compressor uses adaptive_avg_pool1d with lengths MPS does not support.
        device_manager.patch_adaptive_avg_pool1d_for_mps()

    model_id = OmegaConf.select(full_cfg.encoder, "model_id")
    batch_size = OmegaConf.select(full_cfg.encoder, "batch_size")
    text_column = OmegaConf.select(full_cfg.encoder, "text_column")
    created_at_column = OmegaConf.select(full_cfg.encoder, "created_at_column")
    partition_cols = OmegaConf.select(full_cfg.encoder, "partition_cols")
    output_dir = resolve_path(full_cfg.encoder.output_path)

    # load data
    df = load_decompositions_df(resolve_path(full_cfg.data.tweets_path),
                                resolve_path(full_cfg.data.decompositions_path))
    # Same day definition as in the annotations: US Eastern time, not UTC (see loader).
    df[partition_cols] = to_created_at_day(df[created_at_column])

    # Compose SentenceTransformer
    model = SentenceTransformer(
        model_id,
        model_kwargs = {
            "torch_dtype": torch.bfloat16,"attn_implementation": "sdpa",  # We support flash_attention_2; sdpa; eager
            "trust_remote_code": True
        },
        trust_remote_code=True,
        tokenizer_kwargs={"padding_side": "left"},
        device=device,
    )

    # Remove the partitions of an earlier run: write_to_dataset adds new files next to existing
    # ones, so every tweet would be stored twice. Other files in output_dir are kept.
    for old_partition in output_dir.glob(f"{partition_cols[0]}=*"):
        shutil.rmtree(old_partition)

    for start in tqdm(range(0, len(df), batch_size)):
        batch_df = df.iloc[start: start + batch_size]

        text_list = [" ".join(item.strip() for item in row if item.strip())
                     for row in batch_df[text_column]]

        vecs = model.encode(
            text_list,
            normalize_embeddings=True,
            compression_ratio=0.3333,
            show_progress_bar=True,
            batch_size=batch_size,
            device=device,
        )

        table = pa.Table.from_pandas(batch_df.assign(embedding=[vec.tolist() for vec in vecs]),
                                     preserve_index=False)

        # Numbered file names keep the rows of each day in input order when the dataset is read
        # back (the default names are random), so the mapper sees the same order on every run.
        pq.write_to_dataset(table, root_path=output_dir, partition_cols=partition_cols,
                            basename_template=f"batch-{start // batch_size:05d}-{{i}}.parquet")
