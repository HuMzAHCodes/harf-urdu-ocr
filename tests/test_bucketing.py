"""Tests for width bucketing, BucketBatchSampler, and LineDataset batching.

Concept: line-dataset-and-bucketing. Requirements: FR-06. Tests: TC-13.
"""

import io
import tarfile
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from harf.data.bucketing import (
    DEFAULT_WIDTH_BUCKETS,
    BucketBatchSampler,
    assign_width_bucket,
    compute_padding_fraction,
)
from harf.data.datasets import LineDataset, collate_line_batch, make_collate_fn
from harf.data.manifest import build_manifest_entry
from harf.data.vocabulary import build_vocabulary


def test_assign_width_bucket_and_padding_fraction():
    """TC-13: each width maps to its smallest fitting bucket and padding stays low."""
    assert assign_width_bucket(80) == 128
    assert assign_width_bucket(128) == 128
    assert assign_width_bucket(129) == 256
    assert assign_width_bucket(584) == 640
    assert assign_width_bucket(1160) == 1280
    assert assign_width_bucket(1600) == 1600

    realistic_widths = [160, 240, 350, 480, 584, 628, 724, 864, 1040, 1160]
    padding_fraction = compute_padding_fraction(realistic_widths)
    # Without bucketing (all padded to 1600), waste would exceed 60%.
    assert padding_fraction < 0.20


def test_bucket_batch_sampler_groups_uniform_buckets_and_respects_epoch():
    """TC-13: every batch yielded comes from one width bucket."""
    widths = [100, 120, 200, 220, 600, 610, 620, 1100]
    sampler = BucketBatchSampler(widths, batch_size=2, shuffle=True, seed=7)

    batches_epoch_0 = list(sampler)
    assert len(batches_epoch_0) == len(sampler) == 5
    assert sorted(idx for batch in batches_epoch_0 for idx in batch) == list(range(len(widths)))

    for batch_indices in batches_epoch_0:
        batch_buckets = {assign_width_bucket(widths[item_index]) for item_index in batch_indices}
        assert len(batch_buckets) == 1

    # Re-running the same epoch reproduces exact order; advancing epoch changes it.
    assert list(sampler) == batches_epoch_0
    sampler.set_epoch(1)
    batches_epoch_1 = list(sampler)
    assert len(batches_epoch_1) == len(sampler)

    drop_last_sampler = BucketBatchSampler(widths, batch_size=2, drop_last=True, shuffle=False)
    drop_last_batches = list(drop_last_sampler)
    assert len(drop_last_batches) == len(drop_last_sampler) == 3
    assert all(len(batch) == 2 for batch in drop_last_batches)


def test_line_dataset_and_dataloader_with_disk_and_tar_shards(tmp_path: Path):
    """TC-13: DataLoader + BucketBatchSampler collates disk & shard lines to bucket width."""
    vocabulary = build_vocabulary(
        ["\u06a9\u062a\u0627\u0628 \u06c1\u06d2", "\u067e\u0627\u06a9\u0633\u062a\u0627\u0646"],
        min_frequency=1,
    )

    # Disk image 1: 50x32 -> scaled_width 100 -> bucket 128
    disk_img_1 = tmp_path / "img1.png"
    Image.new("L", (50, 32), color=255).save(disk_img_1)

    # Disk image 2: 60x32 -> scaled_width 120 -> bucket 128
    disk_img_2 = tmp_path / "img2.png"
    Image.new("L", (60, 32), color=255).save(disk_img_2)

    # Tar shard image 3: 150x32 -> scaled_width 300 -> bucket 384
    tar_path = tmp_path / "shards" / "sample.tar"
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    png_buf = io.BytesIO()
    Image.new("L", (150, 32), color=255).save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()
    with tarfile.open(tar_path, mode="w") as tar_handle:
        tar_info = tarfile.TarInfo(name="shard_line.png")
        tar_info.size = len(png_bytes)
        tar_handle.addfile(tar_info, io.BytesIO(png_bytes))

    entries = [
        build_manifest_entry(
            line_id="disk_1",
            image_path="img1.png",
            raw_text="\u06a9\u062a\u0627\u0628",
            source="upti",
            split="train",
            scaled_width=100,
        ),
        build_manifest_entry(
            line_id="shard_1",
            image_path="shards/sample.tar#shard_line.png",
            raw_text="\u067e\u0627\u06a9\u0633\u062a\u0627\u0646",
            source="synthetic",
            split="train",
            scaled_width=300,
        ),
        build_manifest_entry(
            line_id="disk_2",
            image_path="img2.png",
            raw_text="\u06c1\u06d2",
            source="upti",
            split="train",
            # Leave scaled_width=None to test lazy header width fallback too.
            scaled_width=None,
        ),
    ]

    dataset = LineDataset(entries, tmp_path, vocabulary)
    assert len(dataset) == 3
    assert dataset.skipped_infeasible_count == 0

    sampler = BucketBatchSampler(dataset.widths, batch_size=2, shuffle=False)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=make_collate_fn(
            bucket_boundaries=DEFAULT_WIDTH_BUCKETS,
            pad_id=vocabulary.pad_id,
        ),
    )

    batches = list(loader)
    dataset.close()

    assert len(batches) == 2
    # Bucket 128 batch (disk_1 width 100 + disk_2 width 120)
    first_batch = batches[0]
    assert tuple(first_batch.images.shape) == (2, 1, 64, 128)
    assert torch.all(first_batch.images[0, :, :, 100:] == 1.0)
    assert tuple(first_batch.target_lengths.tolist()) == (4, 2)
    assert first_batch.targets_padded[1, 2:].tolist() == [vocabulary.pad_id, vocabulary.pad_id]
    assert first_batch.targets_concat.numel() == 6

    # Bucket 384 batch (shard_1 width 300)
    second_batch = batches[1]
    assert tuple(second_batch.images.shape) == (1, 1, 64, 384)
    assert second_batch.line_ids == ("shard_1",)


def test_line_dataset_filters_ctc_infeasible_rows(tmp_path: Path):
    """D-55: LineDataset drops rows too narrow for CTC and records skipped count."""
    vocabulary = build_vocabulary(["\u06a9\u062a\u0627\u0628"], min_frequency=1)
    narrow_path = tmp_path / "narrow.png"
    wide_path = tmp_path / "wide.png"
    Image.new("L", (4, 64), color=255).save(narrow_path)
    Image.new("L", (40, 64), color=255).save(wide_path)

    entries = [
        # scaled_width 4 -> 1 time step at 4x downsample -> cannot fit 4 chars
        build_manifest_entry(
            line_id="too_narrow",
            image_path="narrow.png",
            raw_text="\u06a9\u062a\u0627\u0628",
            source="upti",
            split="train",
            scaled_width=4,
        ),
        build_manifest_entry(
            line_id="fits_ok",
            image_path="wide.png",
            raw_text="\u06a9\u062a\u0627\u0628",
            source="upti",
            split="train",
            scaled_width=40,
        ),
    ]

    dataset = LineDataset(entries, tmp_path, vocabulary, downsample_factor=4)
    assert len(dataset) == 1
    assert dataset.skipped_infeasible_count == 1
    assert dataset.entries[0].line_id == "fits_ok"


def test_bucketing_and_collate_validation_errors():
    with pytest.raises(ValueError, match="exceeds largest bucket"):
        assign_width_bucket(1700)
    with pytest.raises(ValueError, match="strictly increasing"):
        BucketBatchSampler([100], batch_size=1, bucket_boundaries=(256, 128))
    with pytest.raises(ValueError, match="batch_size"):
        BucketBatchSampler([100], batch_size=0)
    with pytest.raises(ValueError, match="empty batch"):
        collate_line_batch([])
