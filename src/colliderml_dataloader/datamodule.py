"""LightningDataModule base for ColliderML — shard indexing, event splitting, DataLoader creation.

This module provides the top-level integration point.  In most projects you
will NOT subclass ``ColliderMLDataModule`` — you subclass
:class:`~.dataset.ColliderMLDataset` instead and pass it as ``dataset_cls``.
The DataModule simply wires up the data plumbing (shard scanning, event
splitting, DataLoaders) and delegates per-event processing to your Dataset.

Usage sketch::

    from colliderml_dataloader import ColliderMLDataModule
    from my_project.dataset import MyColliderMLDataset

    dm = ColliderMLDataModule(
        data_dir="/path/to/colliderml",
        process="ttbar",
        pileup="pu200",
        max_train_events=50000,
        dataset_cls=MyColliderMLDataset,
        # arbitrary kwargs forwarded to MyColliderMLDataset:
        input_features=["hit_r", "hit_z"],
        knn=[4, 8, 16],
    )
    dm.setup()
    for batch in dm.train_dataloader():
        ...
"""

import logging
from typing import Any

import lightning as L
from lightning.pytorch.utilities import rank_zero_info
from torch.utils.data import DataLoader, default_collate

from .dataset import ColliderMLDataset
from .shard_index import build_shard_index, shard_dir_for

logger = logging.getLogger(__name__)


def predict_collate_fn(batch):
    """Collate function for predict/test stages — preserves per-event metadata.

    Expects each sample to be a tuple whose **last two** elements are
    ``(event_idx, event_dict)``.  The remaining elements are batched by
    ``torch.utils.data.default_collate``, while the metadata is returned as
    plain lists for downstream consumers (e.g. prediction writers).

    Parameters
    ----------
    batch : list[tuple]
        List of samples, each with at least 2 elements.

    Returns
    -------
    tuple
        ``(collated_tensors, event_idxs, events)`` where *collated_tensors*
        is the default-collated result of all-but-last-2 elements.
    """
    # Split each sample: everything before -2 → tensor batch, last two → metadata.
    to_default_collate = [batch[i][:-2] for i in range(len(batch))]
    events = [batch[i][-1] for i in range(len(batch))]
    event_idxs = [batch[i][-2] for i in range(len(batch))]
    default_collated = default_collate(to_default_collate)
    return default_collated, event_idxs, events


class ColliderMLDataModule(L.LightningDataModule):
    """Generic LightningDataModule for ColliderML Parquet data.

    **Split strategy**: The ColliderML release does not provide separate
    train/val/test Parquet files — everything is in a single ``train-*.parquet``
    series.  This module splits **contiguously**::

        events[0 : max_train_events]                        → train
        events[max_train_events : + max_val_events]         → val
        events[+ max_val_events : + max_test_events]        → test

    The split is deterministic given the same *data_dir*, *process*, and
    *pileup*, because ``build_shard_index`` scans shards in sorted order.

    Parameters
    ----------
    data_dir : str
        Root cache directory.  This is **required** — there is no default.
        Set it to wherever your HuggingFace cache or manual download lives
        (formerly ``$COLLIDERML_DATA_DIR``).
    process : str
        Physics process (``"ttbar"``, ``"zprime"``, …).
    pileup : str
        Pileup level (``"pu0"``, ``"pu200"``, …).
    max_train_events : int
        Number of training events (default: 50000).
    max_val_events : int
        Number of validation events (default: 5000).
    max_test_events : int
        Number of test events (default: 5000).
    batch_size : int
        Per-GPU batch size (default: 1).
    num_workers : int
        DataLoader worker processes (default: 8).  Set to 0 for debugging.
    dataset_cls : type
        Dataset class to instantiate — must subclass
        :class:`~.dataset.ColliderMLDataset`.  The base class is the default
        but will raise ``NotImplementedError`` on ``__getitem__``, so you
        almost always want to pass your own subclass.
    **dataset_kwargs
        Extra keyword arguments forwarded to each ``dataset_cls(...)`` call.
        Use this to pass project-specific configuration (feature lists, KNN
        sizes, weighting configs, etc.) to your Dataset subclass.
    """

    def __init__(
        self,
        data_dir: str,
        process: str = "ttbar",
        pileup: str = "pu200",
        max_train_events: int = 50000,
        max_val_events: int = 5000,
        max_test_events: int = 5000,
        batch_size: int = 1,
        num_workers: int = 8,
        dataset_cls: type = ColliderMLDataset,
        **dataset_kwargs: Any,
    ) -> None:
        super().__init__()
        self.data_dir = data_dir
        self.process = process
        self.pileup = pileup
        self.max_train_events = max_train_events
        self.max_val_events = max_val_events
        self.max_test_events = max_test_events
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.dataset_cls = dataset_cls
        self.dataset_kwargs = dataset_kwargs  # forwarded to Dataset.__init__

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self, stage: str | None = None) -> None:
        """Build event indices and create train/val/test datasets.

        Called automatically by Lightning's Trainer.  The work is split into
        three steps:

        1. **Locate shards** — construct paths for tracker-hit and particle
           Parquet directories.
        2. **Build indices** — scan Parquet footers to build ``{event_id: path}``
           maps for both object types.  Only events present in *both* maps are
           kept (intersection).
        3. **Split & instantiate** — carve the ordered event list into
           contiguous train/val/test ranges and create ``dataset_cls`` instances
           for each.
        """
        rank_zero_info(
            "Loading ColliderML dataset for process=%s, pileup=%s …",
            self.process, self.pileup,
        )

        # Total events needed across all splits.
        total_events = self.max_train_events + self.max_val_events + self.max_test_events

        # Resolve shard directory paths.
        hit_shard_dir = shard_dir_for(self.data_dir, self.process, self.pileup, "tracker_hits")
        part_shard_dir = shard_dir_for(self.data_dir, self.process, self.pileup, "particles")

        # Build {event_id → parquet_file} maps (footer-only scan).
        rank_zero_info("Building event index from %s …", hit_shard_dir)
        hit_index = build_shard_index(hit_shard_dir, total_events)
        part_index = build_shard_index(part_shard_dir, total_events)

        # Intersection: only keep events that exist in BOTH object types.
        # (A missing tracker-hits entry for an event that has particles
        #  would cause a KeyError later, so we filter early.)
        all_event_ids = sorted(set(hit_index) & set(part_index))
        if len(all_event_ids) < total_events:
            raise RuntimeError(
                f"Requested {total_events} events, but only {len(all_event_ids)} "
                f"found in {hit_shard_dir} / {part_shard_dir}"
            )
        all_event_ids = all_event_ids[:total_events]

        logger.info("Event index ready: %d events available.", len(all_event_ids))

        # Contiguous sequential split — deterministic and reproducible.
        # train: [0, max_train_events)
        train_ids = all_event_ids[0 : self.max_train_events]
        self.trainset = self.dataset_cls(
            hit_file_map={eid: hit_index[eid] for eid in train_ids},
            part_file_map={eid: part_index[eid] for eid in train_ids},
            event_ids=train_ids,
            stage="fit",
            **self.dataset_kwargs,
        )

        # val: [max_train_events, max_train_events + max_val_events)
        v0 = self.max_train_events
        v1 = v0 + self.max_val_events
        val_ids = all_event_ids[v0:v1]
        self.valset = self.dataset_cls(
            hit_file_map={eid: hit_index[eid] for eid in val_ids},
            part_file_map={eid: part_index[eid] for eid in val_ids},
            event_ids=val_ids,
            stage="validate",
            **self.dataset_kwargs,
        )

        # test: [v1, v1 + max_test_events)
        s0 = v1
        s1 = s0 + self.max_test_events
        test_ids = all_event_ids[s0:s1]
        self.testset = self.dataset_cls(
            hit_file_map={eid: hit_index[eid] for eid in test_ids},
            part_file_map={eid: part_index[eid] for eid in test_ids},
            event_ids=test_ids,
            stage="test",
            **self.dataset_kwargs,
        )

    # ------------------------------------------------------------------
    # DataLoaders
    # ------------------------------------------------------------------

    def train_dataloader(self) -> DataLoader:
        """DataLoader with shuffling and ``drop_last=True``."""
        return DataLoader(
            self.trainset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            drop_last=True,    # avoids uneven final batch
            shuffle=True,      # important for training
            collate_fn=default_collate,
        )

    def val_dataloader(self) -> DataLoader:
        """DataLoader with no shuffling, no dropping."""
        return DataLoader(
            self.valset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            collate_fn=default_collate,
        )

    def test_dataloader(self) -> DataLoader:
        """DataLoader with metadata-preserving ``predict_collate_fn``.

        Test samples are expected to carry ``event_idx`` and an ``event`` dict
        as the last two tuple elements.  ``predict_collate_fn`` strips them
        before tensor batching and returns them separately.
        """
        return DataLoader(
            self.testset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            collate_fn=predict_collate_fn,
        )

    def predict_dataloader(self) -> list[DataLoader]:
        """One DataLoader per split (train/val/test), all with predict collation."""
        return [
            DataLoader(
                self.trainset, batch_size=self.batch_size,
                num_workers=self.num_workers, shuffle=False,
                collate_fn=predict_collate_fn,
            ),
            DataLoader(
                self.valset, batch_size=self.batch_size,
                num_workers=self.num_workers, shuffle=False,
                collate_fn=predict_collate_fn,
            ),
            DataLoader(
                self.testset, batch_size=self.batch_size,
                num_workers=self.num_workers, shuffle=False,
                collate_fn=predict_collate_fn,
            ),
        ]
