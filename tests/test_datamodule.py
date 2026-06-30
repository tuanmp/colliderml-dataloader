"""Smoke tests for colliderml-dataloader — requires local Parquet cache."""

import os
from pathlib import Path

import pytest

from colliderml_dataloader import (
    ColliderMLDataModule,
    ColliderMLDataset,
    build_shard_index,
    predict_collate_fn,
    shard_dir_for,
)

# ---------------------------------------------------------------------------
# Test configuration
# ---------------------------------------------------------------------------

DATA_DIR = os.environ.get("COLLIDERML_DATA_DIR", "/pscratch/sd/p/pmtuan/.cache/colliderml")
_HAS_DATA = Path(DATA_DIR).is_dir()

needs_data = pytest.mark.skipif(not _HAS_DATA, reason="ColliderML data cache not found")


# ---------------------------------------------------------------------------
# shard_index tests
# ---------------------------------------------------------------------------

class TestShardIndex:
    """Validate shard path construction and index building."""

    def test_shard_dir_path(self):
        path = shard_dir_for("/data", "ttbar", "pu0", "tracker_hits")
        assert path.endswith("CERN__ColliderML-Release-1/ttbar_pu0_tracker_hits/data/ttbar_pu0_tracker_hits")

    @needs_data
    def test_build_shard_index_returns_mapping(self):
        path = shard_dir_for(DATA_DIR, "ttbar", "pu0", "tracker_hits")
        index = build_shard_index(path, max_events=10)
        assert isinstance(index, dict)
        assert len(index) == 10
        for eid, filepath in index.items():
            assert isinstance(eid, int)
            assert filepath.endswith(".parquet")

    def test_build_shard_index_missing_dir_raises(self):
        with pytest.raises(FileNotFoundError):
            build_shard_index("/nonexistent/path", max_events=10)


# ---------------------------------------------------------------------------
# ColliderMLDataset tests
# ---------------------------------------------------------------------------

class TestColliderMLDataset:
    """Validate the abstract base dataset lifecycle."""

    @needs_data
    def test_abstract_process_event_raises(self):
        """Base class should raise NotImplementedError on __getitem__."""
        hit_path = shard_dir_for(DATA_DIR, "ttbar", "pu0", "tracker_hits")
        hit_index = build_shard_index(hit_path, max_events=2)
        part_path = shard_dir_for(DATA_DIR, "ttbar", "pu0", "particles")
        part_index = build_shard_index(part_path, max_events=2)

        all_ids = sorted(set(hit_index) & set(part_index))[:2]
        ds = ColliderMLDataset(
            hit_file_map={eid: hit_index[eid] for eid in all_ids},
            part_file_map={eid: part_index[eid] for eid in all_ids},
            event_ids=all_ids,
            stage="fit",
        )
        with pytest.raises(NotImplementedError):
            ds[0]

    @needs_data
    def test_len_matches_event_ids(self):
        hit_path = shard_dir_for(DATA_DIR, "ttbar", "pu0", "tracker_hits")
        hit_index = build_shard_index(hit_path, max_events=3)
        part_path = shard_dir_for(DATA_DIR, "ttbar", "pu0", "particles")
        part_index = build_shard_index(part_path, max_events=3)

        all_ids = sorted(set(hit_index) & set(part_index))[:3]
        ds = ColliderMLDataset(
            hit_file_map={eid: hit_index[eid] for eid in all_ids},
            part_file_map={eid: part_index[eid] for eid in all_ids},
            event_ids=all_ids,
            stage="fit",
        )
        assert len(ds) == 3

    @needs_data
    def test_cached_event_not_reloaded(self, mocker):
        """Second access to the same event should use cache, not re-read."""
        from colliderml_dataloader.dataset import ColliderMLDataset as CDS

        hit_path = shard_dir_for(DATA_DIR, "ttbar", "pu0", "tracker_hits")
        hit_index = build_shard_index(hit_path, max_events=2)
        part_path = shard_dir_for(DATA_DIR, "ttbar", "pu0", "particles")
        part_index = build_shard_index(part_path, max_events=2)

        eids = sorted(set(hit_index) & set(part_index))[:2]

        class MinimalDS(CDS):
            def _process_event(self, hits_raw, parts_raw, event_idx):
                return (len(hits_raw), len(parts_raw))

        ds = MinimalDS(
            hit_file_map={eid: hit_index[eid] for eid in eids},
            part_file_map={eid: part_index[eid] for eid in eids},
            event_ids=eids,
            stage="fit",
        )
        spy = mocker.spy(ds, "_load_event")
        ds[0]
        ds[0]  # second access — should be cached
        assert spy.call_count == 1  # loaded only once

    @needs_data
    def test_subclass_processes_event(self):
        """A minimal subclass should return processed data."""
        hit_path = shard_dir_for(DATA_DIR, "ttbar", "pu0", "tracker_hits")
        hit_index = build_shard_index(hit_path, max_events=2)
        part_path = shard_dir_for(DATA_DIR, "ttbar", "pu0", "particles")
        part_index = build_shard_index(part_path, max_events=2)

        eids = sorted(set(hit_index) & set(part_index))[:2]

        class MinimalDS(ColliderMLDataset):
            def _process_event(self, hits_raw, parts_raw, event_idx):
                return {
                    "n_hits": len(hits_raw),
                    "n_parts": len(parts_raw),
                    "event_idx": event_idx,
                }

        ds = MinimalDS(
            hit_file_map={eid: hit_index[eid] for eid in eids},
            part_file_map={eid: part_index[eid] for eid in eids},
            event_ids=eids,
            stage="fit",
        )
        result = ds[0]
        assert result["n_hits"] > 0
        assert result["n_parts"] > 0
        assert result["event_idx"] == 0

    @needs_data
    def test_kwargs_forwarded_to_subclass(self):
        """Extra keyword args should be available in _process_event via self._kwargs."""
        hit_path = shard_dir_for(DATA_DIR, "ttbar", "pu0", "tracker_hits")
        hit_index = build_shard_index(hit_path, max_events=2)
        part_path = shard_dir_for(DATA_DIR, "ttbar", "pu0", "particles")
        part_index = build_shard_index(part_path, max_events=2)

        eids = sorted(set(hit_index) & set(part_index))[:2]

        class KwargDS(ColliderMLDataset):
            def _process_event(self, hits_raw, parts_raw, event_idx):
                return self._kwargs

        ds = KwargDS(
            hit_file_map={eid: hit_index[eid] for eid in eids},
            part_file_map={eid: part_index[eid] for eid in eids},
            event_ids=eids,
            stage="fit",
            custom_param=42,
            another="hello",
        )
        kwargs = ds[0]
        assert kwargs["custom_param"] == 42
        assert kwargs["another"] == "hello"

    @needs_data
    def test_stage_accessible(self):
        """'stage' should be accessible from within _process_event."""
        hit_path = shard_dir_for(DATA_DIR, "ttbar", "pu0", "tracker_hits")
        hit_index = build_shard_index(hit_path, max_events=2)
        part_path = shard_dir_for(DATA_DIR, "ttbar", "pu0", "particles")
        part_index = build_shard_index(part_path, max_events=2)

        eids = sorted(set(hit_index) & set(part_index))[:2]

        class StageDS(ColliderMLDataset):
            def _process_event(self, hits_raw, parts_raw, event_idx):
                return self.stage

        ds = StageDS(
            hit_file_map={eid: hit_index[eid] for eid in eids},
            part_file_map={eid: part_index[eid] for eid in eids},
            event_ids=eids,
            stage="validate",
        )
        assert ds[0] == "validate"


# ---------------------------------------------------------------------------
# predict_collate_fn tests
# ---------------------------------------------------------------------------

class TestPredictCollateFn:
    """Validate the predict collation function."""

    def test_splits_metadata_from_tensors(self):
        import torch

        batch = [
            (torch.tensor([1.0]), torch.tensor([2.0]), 0, {"event": "A"}),
            (torch.tensor([3.0]), torch.tensor([4.0]), 1, {"event": "B"}),
        ]
        collated, event_idxs, events = predict_collate_fn(batch)
        assert collated[0].shape == (2, 1)  # first tensor stacked
        assert collated[1].shape == (2, 1)  # second tensor stacked
        assert event_idxs == [0, 1]
        assert events == [{"event": "A"}, {"event": "B"}]


# ---------------------------------------------------------------------------
# ColliderMLDataModule integration tests
# ---------------------------------------------------------------------------

class TestColliderMLDataModule:
    """End-to-end integration test with real Parquet data."""

    @needs_data
    def test_setup_creates_train_val_test_sets(self):
        dm = ColliderMLDataModule(
            data_dir=DATA_DIR,
            process="ttbar",
            pileup="pu0",
            max_train_events=2,
            max_val_events=1,
            max_test_events=1,
            batch_size=1,
            num_workers=0,
        )
        dm.setup("fit")
        assert len(dm.trainset) == 2
        assert len(dm.valset) == 1
        assert len(dm.testset) == 1

    @needs_data
    def test_setup_insufficient_events_raises(self):
        dm = ColliderMLDataModule(
            data_dir=DATA_DIR,
            process="ttbar",
            pileup="pu0",
            max_train_events=50000000,  # impossibly large
            max_val_events=1,
            max_test_events=1,
        )
        with pytest.raises(RuntimeError, match="Requested.*events"):
            dm.setup()

    @needs_data
    def test_default_dataset_cls_fails_on_getitem(self):
        """Using the base ColliderMLDataset directly should raise."""
        dm = ColliderMLDataModule(
            data_dir=DATA_DIR,
            process="ttbar",
            pileup="pu0",
            max_train_events=2,
            max_val_events=1,
            max_test_events=1,
            num_workers=0,
        )
        dm.setup("fit")
        with pytest.raises(NotImplementedError):
            dm.trainset[0]

    @needs_data
    def test_custom_dataset_cls_dataloader(self):
        """A minimal subclass should work end-to-end through a DataLoader."""
        class TrivialDS(ColliderMLDataset):
            def _process_event(self, hits_raw, parts_raw, event_idx):
                return (
                    len(hits_raw),
                    len(parts_raw),
                    event_idx,
                    {},  # event metadata
                )

        dm = ColliderMLDataModule(
            data_dir=DATA_DIR,
            process="ttbar",
            pileup="pu0",
            max_train_events=2,
            max_val_events=1,
            max_test_events=1,
            batch_size=1,
            num_workers=0,
            dataset_cls=TrivialDS,
            extra_param="test",
        )
        dm.setup("fit")

        # train_dataloader uses default_collate — should pack tuples
        train_loader = dm.train_dataloader()
        batch = next(iter(train_loader))
        assert isinstance(batch, list)
        assert len(batch) == 4

        # predict_dataloader uses predict_collate_fn — splits metadata
        pred_loaders = dm.predict_dataloader()
        batch, event_idxs, events = next(iter(pred_loaders[2]))  # testset
        assert isinstance(event_idxs, list)
        assert isinstance(events, list)

    @needs_data
    def test_stage_passed_to_dataset(self):
        """Verify stage is correctly forwarded to each split."""
        captured_stages = []

        class SpyDS(ColliderMLDataset):
            def _process_event(self, hits_raw, parts_raw, event_idx):
                captured_stages.append(self.stage)
                return (0, 0, 0, {})

        dm = ColliderMLDataModule(
            data_dir=DATA_DIR,
            process="ttbar",
            pileup="pu0",
            max_train_events=2,
            max_val_events=1,
            max_test_events=1,
            batch_size=1,
            num_workers=0,
            dataset_cls=SpyDS,
        )
        dm.setup()
        # Access one item from each split
        dm.trainset[0]
        dm.valset[0]
        dm.testset[0]

        assert captured_stages == ["fit", "validate", "test"]
