"""PyTorch Dataset and width-bucketed collate function for Urdu line OCR.

Concept: line-dataset-and-bucketing. Requirements: FR-05, FR-06. Tests: TC-13.
Decisions: D-51 to D-55.
"""

from __future__ import annotations

import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from harf.data.bucketing import DEFAULT_WIDTH_BUCKETS, assign_width_bucket
from harf.data.manifest import ManifestEntry
from harf.data.preprocessing import (
    DEFAULT_DOWNSAMPLE_FACTOR,
    PreprocessConfig,
    align_width,
    compute_scaled_width,
    is_ctc_feasible,
    preprocess_line_image,
)
from harf.data.shards import load_shard_image, parse_shard_image_path
from harf.data.vocabulary import PAD_ID, CharacterVocabulary


@dataclass(frozen=True)
class LineSample:
    """One preprocessed line image paired with its encoded target sequence.

    Attributes:
        image_tensor: Float32 tensor of shape ``(1, height, scaled_width)``.
        target_ids: 1D long tensor of encoded character IDs.
        text: Canonical normalised text string.
        line_id: Manifest line identifier.
        scaled_width: Unpadded preprocessed width at height 64.
    """

    image_tensor: torch.Tensor
    target_ids: torch.Tensor
    text: str
    line_id: str
    scaled_width: int


@dataclass(frozen=True)
class LineBatch:
    """Collated mini-batch supporting both CTC and sequence-to-sequence models.

    Attributes:
        images: ``(batch, 1, height, batch_width)`` float32 tensor in ``[-1.0, 1.0]``.
        targets_concat: ``(sum_target_lengths,)`` long tensor for ``CTCLoss``.
        targets_padded: ``(batch, max_target_length)`` long tensor padded with ``pad_id``.
        target_lengths: ``(batch,)`` long tensor of label lengths.
        scaled_widths: ``(batch,)`` long tensor of unpadded widths per sample.
        texts: Canonical text strings in batch order.
        line_ids: Manifest identifiers in batch order.
    """

    images: torch.Tensor
    targets_concat: torch.Tensor
    targets_padded: torch.Tensor
    target_lengths: torch.Tensor
    scaled_widths: torch.Tensor
    texts: tuple[str, ...]
    line_ids: tuple[str, ...]


# CONCEPT: line-dataset-and-bucketing
class LineDataset(Dataset[LineSample]):
    """Dataset reading manifest entries from disk or ``.tar`` shards (FR-05, D-54, D-55).

    Filters rows failing CTC feasibility once during initialisation so batch sizes
    stay predictable and skipped counts remain explicit (D-55).

    Attributes:
        entries: Kept ``ManifestEntry`` objects after CTC feasibility filtering.
        widths: Unpadded scaled widths matching ``entries`` (passed to ``BucketBatchSampler``).
        skipped_infeasible_count: Number of rows dropped because CTC could not fit them.
    """

    def __init__(
        self,
        entries: Sequence[ManifestEntry],
        data_root: Path,
        vocabulary: CharacterVocabulary,
        *,
        preprocess_config: PreprocessConfig | None = None,
        downsample_factor: int = DEFAULT_DOWNSAMPLE_FACTOR,
        filter_ctc_infeasible: bool = True,
        add_bos_eos: bool = False,
    ) -> None:
        """Initialise dataset index, filter CTC-infeasible rows, and cache widths.

        Args:
            entries: Validated ``ManifestEntry`` items for one split.
            data_root: Base directory resolving ``entry.image_path`` (and ``.tar`` paths).
            vocabulary: Frozen ``CharacterVocabulary`` used to encode labels.
            preprocess_config: Optional preprocessing config overrides.
            downsample_factor: Horizontal CNN stride used for CTC feasibility checks.
            filter_ctc_infeasible: If True, drops rows whose label is too long for CTC.
            add_bos_eos: If True, wraps encoded target IDs with ``<bos>`` and ``<eos>``.
        """
        self.data_root = data_root
        self.vocabulary = vocabulary
        self.preprocess_config = preprocess_config or PreprocessConfig()
        self.downsample_factor = downsample_factor
        self.add_bos_eos = add_bos_eos
        self._tar_cache: dict[Path, tarfile.TarFile] = {}

        kept_entries: list[ManifestEntry] = []
        kept_widths: list[int] = []
        encoded_targets: list[list[int]] = []
        skipped_infeasible_count = 0

        for entry in entries:
            target_ids = vocabulary.encode(entry.text, add_bos_eos=add_bos_eos)
            if entry.scaled_width is not None:
                scaled_width = entry.scaled_width
            else:
                with self._open_raw_image(entry.image_path) as raw_image:
                    scaled_width = compute_scaled_width(
                        raw_image.width,
                        raw_image.height,
                        target_height=self.preprocess_config.target_height,
                        max_width=self.preprocess_config.max_width,
                    )

            if filter_ctc_infeasible and not is_ctc_feasible(
                scaled_width,
                target_ids,
                downsample_factor=downsample_factor,
            ):
                skipped_infeasible_count += 1
                continue

            kept_entries.append(entry)
            kept_widths.append(scaled_width)
            encoded_targets.append(target_ids)

        self.entries = kept_entries
        self.widths = kept_widths
        self._encoded_targets = encoded_targets
        self.skipped_infeasible_count = skipped_infeasible_count

    def _open_raw_image(self, image_path: str) -> Image.Image:
        """Open one image from a ``.tar`` shard or plain file under ``data_root``."""
        shard_ref = parse_shard_image_path(image_path)
        if shard_ref is not None:
            relative_tar_path, member_name = shard_ref
            return load_shard_image(
                self.data_root / relative_tar_path,
                member_name,
                tar_cache=self._tar_cache,
            )

        disk_path = self.data_root / image_path
        if not disk_path.exists():
            raise FileNotFoundError(f"Line image not found: {disk_path}")
        with Image.open(disk_path) as opened_image:
            return opened_image.convert("L")

    def close(self) -> None:
        """Close any cached ``.tar`` file handles opened by this dataset instance."""
        for tar_handle in self._tar_cache.values():
            tar_handle.close()
        self._tar_cache.clear()

    def __len__(self) -> int:
        """Return number of kept samples in the dataset."""
        return len(self.entries)

    def __getitem__(self, item_index: int) -> LineSample:
        """Load, preprocess, and encode one line sample by index."""
        entry = self.entries[item_index]
        scaled_width = self.widths[item_index]
        target_ids = self._encoded_targets[item_index]

        with self._open_raw_image(entry.image_path) as raw_image:
            image_tensor = preprocess_line_image(
                raw_image,
                target_width=scaled_width,
                config=self.preprocess_config,
            )
            # (1, target_height, scaled_width)

        return LineSample(
            image_tensor=image_tensor,
            target_ids=torch.tensor(target_ids, dtype=torch.long),
            text=entry.text,
            line_id=entry.line_id,
            scaled_width=scaled_width,
        )


def collate_line_batch(
    samples: Sequence[LineSample],
    *,
    bucket_boundaries: Sequence[int] | None = DEFAULT_WIDTH_BUCKETS,
    pad_id: int = PAD_ID,
) -> LineBatch:
    """Right-pad a list of ``LineSample`` items into a ``LineBatch`` (FR-06, TC-13).

    Images are padded with ``+1.0`` (paper white, D-49) up to the bucket ceiling
    containing the widest sample in the batch (or multiple-of-4 aligned max width
    when ``bucket_boundaries`` is None).

    Args:
        samples: Non-empty sequence of ``LineSample`` items.
        bucket_boundaries: Bucket widths used to choose ``batch_width``.
        pad_id: Token ID used to pad ``targets_padded``.

    Returns:
        Collated ``LineBatch``.

    Raises:
        ValueError: If ``samples`` is empty.
    """
    if not samples:
        raise ValueError("Cannot collate an empty batch")

    batch_size = len(samples)
    image_height = samples[0].image_tensor.shape[1]
    max_sample_width = max(sample.image_tensor.shape[-1] for sample in samples)
    batch_width = (
        assign_width_bucket(max_sample_width, bucket_boundaries)
        if bucket_boundaries is not None
        else align_width(max_sample_width)
    )

    # Paper-white padding (+1.0) avoids dark vertical border edges after the last glyph.
    images = torch.ones((batch_size, 1, image_height, batch_width), dtype=torch.float32)
    # (batch_size, 1, image_height, batch_width)

    target_lengths_list = [int(sample.target_ids.numel()) for sample in samples]
    max_target_length = max(target_lengths_list)
    targets_padded = torch.full(
        (batch_size, max_target_length),
        fill_value=pad_id,
        dtype=torch.long,
    )
    # (batch_size, max_target_length)

    for batch_index, sample in enumerate(samples):
        sample_width = sample.image_tensor.shape[-1]
        images[batch_index, :, :, :sample_width] = sample.image_tensor
        target_length = target_lengths_list[batch_index]
        targets_padded[batch_index, :target_length] = sample.target_ids

    targets_concat = torch.cat([sample.target_ids for sample in samples], dim=0)
    # (sum_target_lengths,)
    target_lengths = torch.tensor(target_lengths_list, dtype=torch.long)
    # (batch_size,)
    scaled_widths = torch.tensor([sample.scaled_width for sample in samples], dtype=torch.long)
    # (batch_size,)

    return LineBatch(
        images=images,
        targets_concat=targets_concat,
        targets_padded=targets_padded,
        target_lengths=target_lengths,
        scaled_widths=scaled_widths,
        texts=tuple(sample.text for sample in samples),
        line_ids=tuple(sample.line_id for sample in samples),
    )


def make_collate_fn(
    *,
    bucket_boundaries: Sequence[int] | None = DEFAULT_WIDTH_BUCKETS,
    pad_id: int = PAD_ID,
):
    """Return a picklable collate callable configured with ``bucket_boundaries`` and ``pad_id``."""
    return partial(collate_line_batch, bucket_boundaries=bucket_boundaries, pad_id=pad_id)
