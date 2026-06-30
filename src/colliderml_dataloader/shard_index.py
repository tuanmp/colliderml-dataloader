"""Build event-id → Parquet-shard indices from ColliderML HuggingFace data.

The ColliderML dataset is stored on HuggingFace as Parquet shards (100 events
per file, one row group per file).  Rather than scanning data rows to discover
which events live in which files, this module reads only the **file footers**
(Parquet metadata) — the ``event_id`` column's min/max statistics are enough
to enumerate all events in a shard.  This is ~1000× cheaper than a full table
scan and adds negligible I/O to the setup phase.

Usage::

    from colliderml_dataloader import shard_dir_for, build_shard_index

    path = shard_dir_for(data_dir, "ttbar", "pu200", "tracker_hits")
    index = build_shard_index(path, max_events=50000)
    # index → {0: "train-00000-of-01000.parquet", ...}
"""

from pathlib import Path

import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# ColliderML release constants
# ---------------------------------------------------------------------------

# HuggingFace dataset IDs replace "/" with "__" in their on-disk layout.
DATASET_ID_PATH = "CERN__ColliderML-Release-1"

# Columns extracted from particle Parquet shards (via colliderml.polars.explode_particles).
PARTICLE_FEATURES = ["particle_id", "px", "py", "pz", "primary", "pdg_id", "event_id"]

# Columns extracted from tracker-hit Parquet shards (via colliderml.polars.explode_tracker_hits).
TRACKER_HIT_FEATURES = ["x", "y", "z", "particle_id", "event_id"]


def shard_dir_for(data_dir: str, process: str, pileup: str, obj: str) -> str:
    """Build the file-system path to a shard directory for a given object type.

    The on-disk convention follows the HuggingFace cache layout::

        {data_dir}/CERN__ColliderML-Release-1/{process}_{pileup}_{obj}/data/{process}_{pileup}_{obj}/

    Parameters
    ----------
    data_dir : str
        Root cache directory (e.g. ``$COLLIDERML_DATA_DIR``).
    process : str
        Physics process name (e.g. ``"ttbar"``).
    pileup : str
        Pileup level (e.g. ``"pu200"``).
    obj : str
        Object type: ``"tracker_hits"``, ``"particles"``, ``"tracks"``, or
        ``"calo_hits"``.

    Returns
    -------
    str
        Absolute path to the directory containing ``train-*.parquet`` files.
    """
    name = f"{process}_{pileup}_{obj}"
    return str(Path(data_dir) / DATASET_ID_PATH / name / "data" / name)


def build_shard_index(shard_dir: str, max_events: int) -> dict[int, str]:
    """Build ``{event_id: file_path}`` by reading Parquet footers only.

    Assumptions about the Parquet layout (true for ColliderML):

    - 100 events per shard file,
    - one row group per file,
    - ``event_id`` is a contiguous integer range per shard.

    The function reads only the **column statistics** from the Parquet footer
    to learn the min/max ``event_id`` in each file.  No data rows are scanned.

    Parameters
    ----------
    shard_dir : str
        Directory containing ``train-XXXXX-of-YYYYY.parquet`` shards.
    max_events : int
        Stop after this many events are indexed.  Use a small value during
        development to keep setup fast.

    Returns
    -------
    dict[int, str]
        Mapping ``event_id → absolute .parquet path``.

    Raises
    ------
    FileNotFoundError
        If the shard directory does not exist or contains no ``train-*.parquet``
        files.
    """
    index: dict[int, str] = {}
    count = 0

    # Sorted glob ensures deterministic index order across runs.
    for path in sorted(Path(shard_dir).glob("train-*.parquet")):
        pf = pq.ParquetFile(str(path))

        # Locate the event_id column in the schema so we can read its stats.
        col_idx = pf.schema_arrow.get_field_index("event_id")

        # Parquet column statistics give us min/max without scanning data.
        stats = pf.metadata.row_group(0).column(col_idx).statistics

        # event_id is contiguous within each shard, so iterating min..max
        # covers every event in the file.
        for eid in range(int(stats.min), int(stats.max) + 1):
            index[eid] = str(path)
            count += 1
            if count >= max_events:
                return index

    if count == 0:
        raise FileNotFoundError(
            f"No 'train-*.parquet' shards found in {shard_dir}. "
            f"Is the data downloaded? Try: "
            f"huggingface-cli download CERN/ColliderML-Release-1 "
            f"--local-dir {shard_dir.rsplit('/', 1)[0]}"
        )

    return index
