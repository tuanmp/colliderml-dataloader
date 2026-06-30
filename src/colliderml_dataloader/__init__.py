"""colliderml-dataloader — Generic LightningDataModule base for ColliderML.

This package provides the **data plumbing** layer: Parquet lookup, polars
explode, in-memory caching, event splitting, and DataLoader creation.  It
does **not** include any model-specific processing (feature derivation,
labelling, KNN pyramids, etc.) — those belong in your project.

The central design pattern is the :class:`~.dataset.ColliderMLDataset` abstract
base class with a single hook to override::

    class MyDataset(ColliderMLDataset):
        def _process_event(self, hits_raw, parts_raw, event_idx):
            # Your per-event logic here — returns model-ready tensors.
            return (...)
"""

from .dataset import ColliderMLDataset
from .datamodule import ColliderMLDataModule, predict_collate_fn
from .shard_index import build_shard_index, shard_dir_for

__all__ = [
    "ColliderMLDataModule",
    "ColliderMLDataset",
    "predict_collate_fn",
    "build_shard_index",
    "shard_dir_for",
]
