# colliderml-dataloader

Generic LightningDataModule base for the [ColliderML](https://huggingface.co/datasets/CERN/ColliderML-Release-1) dataset.  Handles the shared data plumbing — Parquet I/O, polars explode, in-memory caching, event splitting, DataLoader creation — so each project only needs to implement its own per-event processing logic.

## Features

- **Footer-only shard indexing** — reads Parquet metadata (not data rows), ~1000× faster than full table scan during setup.
- **polars lazy I/O** — predicate pushdown so only relevant row groups are read from disk.
- **In-memory cache** — raw DataFrames cached per `event_id`, avoiding re-reads across epochs.
- **Abstract base class** — single `_process_event` hook to override; everything else is handled.
- **Lightning-native** — drop-in `LightningDataModule` with train/val/test/predict DataLoaders.
- **Zero model dependencies** — no `torch-geometric`, no KNN, no RandLANet code. Pure data plumbing.

## Installation

**Prerequisites**: Python ≥ 3.11 and a local copy of the ColliderML Parquet data (see [Data Setup](#data-setup)).

### Install from Git (recommended — no clone needed)

```bash
# With pip
pip install git+https://github.com/tuanmp/colliderml-dataloader.git

# With uv
uv pip install git+https://github.com/tuanmp/colliderml-dataloader.git
```

### Declare as a dependency in pyproject.toml

```toml
[project]
dependencies = [
    "colliderml-dataloader @ git+https://github.com/tuanmp/colliderml-dataloader.git",
]

# Or with uv add:
# uv add "colliderml-dataloader @ git+https://github.com/tuanmp/colliderml-dataloader.git"
```

### From a local clone

```bash
git clone https://github.com/tuanmp/colliderml-dataloader.git
cd colliderml-dataloader

# Editable install (for development)
pip install -e .

# With uv
uv sync

# As a path dependency in another project:
# pyproject.toml
[tool.uv.sources]
colliderml-dataloader = { path = "../colliderml-dataloader" }
```

## Quick Start

```python
from colliderml_dataloader import ColliderMLDataModule, ColliderMLDataset


# 1. Subclass the dataset with your per-event processing.
class MyDataset(ColliderMLDataset):
    def _process_event(self, hits_raw, parts_raw, event_idx):
        """Return model-ready tensors for one event."""
        n_hits = len(hits_raw)
        n_parts = len(parts_raw)

        import torch
        return (
            torch.randn(n_hits, 3),   # xyz
            torch.randn(n_hits, 4),   # features
            torch.zeros(n_hits),      # labels
            torch.ones(n_hits),       # weights
            event_idx,                # metadata (for predict collation)
            {},                       # event dict
        )


# 2. Create the DataModule.
dm = ColliderMLDataModule(
    data_dir="/path/to/colliderml",
    process="ttbar",
    pileup="pu200",
    max_train_events=1000,
    max_val_events=100,
    max_test_events=100,
    batch_size=2,
    num_workers=4,
    dataset_cls=MyDataset,
    # Extra kwargs forwarded to MyDataset:
    custom_param=42,
)

# 3. Use with Lightning Trainer.
dm.setup()
for batch in dm.train_dataloader():
    print(batch)
    break
```

## Usage

### The `_process_event` hook

This is the only method you need to implement.  It receives two `pandas.DataFrame` objects:

| Argument | One row per … | Columns |
|----------|---------------|---------|
| `hits_raw` | tracker hit | `x, y, z, particle_id, event_id` |
| `parts_raw` | particle | `particle_id, px, py, pz, primary, pdg_id, event_id` |

Return **any object** — a tuple of tensors, a `NamedTuple`, a dict.  The structure is entirely up to your project.

### Predict/test collation

For predict/test stages, the DataModule uses `predict_collate_fn`, which expects each sample to have **two trailing metadata elements**:

```
(tensor_0, tensor_1, ..., event_idx, event_dict)
```

The first N elements are batched with `torch.utils.data.default_collate`; the last two are returned as plain lists.  See `colliderml_dataloader.predict_collate_fn`.

### Configuring train/val/test splits

The ColliderML release stores all events in a single `train-*.parquet` series.  This module splits **contiguously**:

```
event_ids[0 : max_train_events]                     → train
event_ids[max_train_events : + max_val_events]      → val
event_ids[+ max_val_events : + max_test_events]     → test
```

The split is deterministic — `build_shard_index` scans shards in sorted order.

### Subclassing the DataModule

In most cases you don't need to subclass `ColliderMLDataModule` — just pass `dataset_cls` and `**dataset_kwargs`.  Subclass only if you need custom DataLoader logic (e.g. a different collate function for training):

```python
class MyDataModule(ColliderMLDataModule):
    def train_dataloader(self):
        return DataLoader(self.trainset, ..., collate_fn=my_collate)
```

## API Reference

### `colliderml_dataloader.ColliderMLDataModule`

Generic `LightningDataModule`.  Constructor parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data_dir` | `str` | *(required)* | Root cache directory |
| `process` | `str` | `"ttbar"` | Physics process |
| `pileup` | `str` | `"pu200"` | Pileup level |
| `max_train_events` | `int` | `50000` | Training events |
| `max_val_events` | `int` | `5000` | Validation events |
| `max_test_events` | `int` | `5000` | Test events |
| `batch_size` | `int` | `1` | Per-GPU batch size |
| `num_workers` | `int` | `8` | DataLoader workers |
| `dataset_cls` | `type` | `ColliderMLDataset` | Dataset subclass |
| `**dataset_kwargs` | — | — | Forwarded to `dataset_cls` |

### `colliderml_dataloader.ColliderMLDataset`

Abstract base `torch.utils.data.Dataset`.  Override method:

- **`_process_event(self, hits_raw, parts_raw, event_idx)`** — transform raw DataFrames → model input.  Raises `NotImplementedError` if not overridden.

Subclass-accessible attributes:

| Attribute | Description |
|-----------|-------------|
| `self.stage` | Lightning stage (`"fit"`, `"validate"`, `"test"`, `"predict"`) |
| `self._kwargs` | Dict of all `**dataset_kwargs` passed from the DataModule |

### `colliderml_dataloader.predict_collate_fn`

Collate function that preserves per-event metadata during predict/test.

### `colliderml_dataloader.build_shard_index(shard_dir, max_events)`

Build `{event_id: file_path}` from Parquet footers.

### `colliderml_dataloader.shard_dir_for(data_dir, process, pileup, obj)`

Construct the filesystem path for a shard directory.

## Data Setup

The package expects the ColliderML Parquet files to be available locally.  Download them from HuggingFace:

```bash
# Set the cache directory
export COLLIDERML_DATA_DIR="${HOME}/.cache/colliderml"

# Download (replace with your process/pileup of interest)
uv run huggingface-cli download CERN/ColliderML-Release-1 \
    --repo-type dataset \
    --local-dir "${COLLIDERML_DATA_DIR}" \
    --include 'ttbar*/train-*.parquet'
```

The expected directory layout:

```
${COLLIDERML_DATA_DIR}/
└── CERN__ColliderML-Release-1/
    ├── ttbar_pu200_tracker_hits/data/ttbar_pu200_tracker_hits/
    │   └── train-00000-of-01000.parquet
    ├── ttbar_pu200_particles/data/ttbar_pu200_particles/
    │   └── train-00000-of-01000.parquet
    └── ...
```

## Development

```bash
# One-time setup
source setup.sh

# Run tests (requires local Parquet cache)
uv run pytest tests/ -v

# Run a specific test
uv run pytest tests/ -v -k "test_cached_event"
```

## License

This project is part of the ATLAS collaboration's software ecosystem.  See the original `segment-to-track` repository for licensing details.
