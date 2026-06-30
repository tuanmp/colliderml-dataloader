"""Abstract base dataset for ColliderML — Parquet I/O, polars explode, and in-memory caching.

The base class handles everything that projects have in common:

1. **Event lookup** — given an ``event_id``, find the correct Parquet shard.
2. **Parquet I/O** — read only the relevant rows via polars ``scan_parquet → filter → collect``.
3. **Polars explode** — ``colliderml.polars`` flattens list columns into one-row-per-hit/particle DataFrames.
4. **In-memory cache** — raw DataFrames are cached by ``event_id`` so repeated accesses (e.g. during ``__getitem__``) avoid re-reading disk.

Subclasses override :meth:`_process_event` to add project-specific logic — feature
derivation, labelling, KNN pyramids, augmentation, etc.  The base never touches
tensors beyond what PyTorch requires for its Dataset interface.
"""

from typing import Any

from torch.utils.data import Dataset as TorchDataset

import polars as pl

from colliderml.polars import explode_particles, explode_tracker_hits

from .shard_index import PARTICLE_FEATURES, TRACKER_HIT_FEATURES


class ColliderMLDataset(TorchDataset):
    """Base dataset — loads ColliderML tracker hits + particles from Parquet.

    Responsibilities
    ----------------
    .. list-table::
       :header-rows: 1

       * - Layer
         - Handled by
       * - event-id → shard lookup
         - ``hit_file_map`` / ``part_file_map`` (pre-built index)
       * - Parquet row filtering
         - ``polars.scan_parquet → filter → collect`` (lazy, pushdown)
       * - list-column explosion
         - ``colliderml.polars.explode_particles / explode_tracker_hits``
       * - in-memory cache
         - ``self._raw_cache`` dict keyed by event_id
       * - per-event processing
         - **subclass** via ``_process_event``

    Subclass contract
    -----------------
    Override ``_process_event(hits_raw, parts_raw, event_idx)``.  You receive
    two ``pandas.DataFrame`` objects (one row per hit, one row per particle)
    and return any object — typically a tuple of ``torch.Tensor`` or a
    ``NamedTuple``.

    Parameters
    ----------
    hit_file_map : dict[int, str]
        Pre-built mapping ``event_id → path/to/train-XXXXX.parquet`` for
        tracker-hit shards.  Built by :func:`~.shard_index.build_shard_index`.
    part_file_map : dict[int, str]
        Same mapping for particle shards.
    event_ids : list[int]
        Ordered list of event IDs this dataset serves.
    stage : str
        Lightning stage (``"fit"``, ``"validate"``, ``"test"``, ``"predict"``).
        Accessible in ``_process_event`` via ``self.stage``.
    **kwargs
        Arbitrary keyword arguments forwarded to ``_process_event`` via
        ``self._kwargs``.  This is the escape hatch — pass anything your
        subclass needs (feature lists, hyperparameters, config dicts, etc.).
    """

    def __init__(
        self,
        hit_file_map: dict[int, str],
        part_file_map: dict[int, str],
        event_ids: list[int],
        stage: str,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.hit_file_map = hit_file_map
        self.part_file_map = part_file_map
        self.event_ids = event_ids
        self.stage = stage
        self._kwargs = kwargs      # subclass-accessible config
        self._raw_cache: dict[int, tuple] = {}   # event_id → (hits_df, parts_df)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.event_ids)

    def __getitem__(self, idx: int):
        # 1. Resolve event_id from ordered list.
        event_id = self.event_ids[idx]

        # 2. Check in-memory cache first — most Dataloader workflows will
        #    have num_workers>1 and may re-access events across epochs.
        cached = self._raw_cache.get(event_id)
        if cached is not None:
            hits_raw, parts_raw = cached
        else:
            # 3. Cache miss — read Parquet, polars explode, store in cache.
            hits_raw, parts_raw = self._load_event(event_id)
            self._raw_cache[event_id] = (hits_raw, parts_raw)

        # 4. Delegate to the subclass for processing.
        return self._process_event(hits_raw, parts_raw, idx)

    # ------------------------------------------------------------------
    # Hook for subclasses
    # ------------------------------------------------------------------

    def _process_event(self, hits_raw, parts_raw, event_idx: int):
        """Transform one event's raw DataFrames into a training sample.

        **Override this** in subclasses.  The base implementation raises
        ``NotImplementedError``.

        Parameters
        ----------
        hits_raw : pandas.DataFrame
            One row per tracker hit.  Columns: ``x, y, z, particle_id, event_id``.
        parts_raw : pandas.DataFrame
            One row per particle.  Columns: ``particle_id, px, py, pz, primary,
            pdg_id, event_id``.
        event_idx : int
            Position in ``self.event_ids``.  Useful for metadata tracking
            (e.g. attaching an event index to the sample).

        Returns
        -------
        Any
            The processed sample.  Convention: a 10-tuple of tensors for
            RandLANet-style models, or a longer tuple with extra metadata
            for predict/test stages.
        """
        raise NotImplementedError(
            "Subclass must implement _process_event()"
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_event(self, event_id: int) -> tuple:
        """Read + explode one event's tracker hits and particles from Parquet.

        Uses polars lazy API for predicate pushdown — the ``filter`` is pushed
        into the Parquet scan so only relevant row groups (or even pages) are
        read from disk.  This is significantly faster than loading the whole
        shard into pandas and then filtering.

        Parameters
        ----------
        event_id : int

        Returns
        -------
        tuple[pandas.DataFrame, pandas.DataFrame]
            ``(hits_raw, parts_raw)`` — each with one row per object.
        """
        hit_file = self.hit_file_map[event_id]
        hits_raw = explode_tracker_hits(
            pl.scan_parquet(hit_file)
            .filter(pl.col("event_id") == event_id)
            .select(TRACKER_HIT_FEATURES)
            .collect()
        )

        part_file = self.part_file_map[event_id]
        parts_raw = explode_particles(
            pl.scan_parquet(part_file)
            .filter(pl.col("event_id") == event_id)
            .select(PARTICLE_FEATURES)
            .collect()
        )

        return hits_raw, parts_raw
