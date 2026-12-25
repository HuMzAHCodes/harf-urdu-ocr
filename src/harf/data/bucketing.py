"""Width bucketing and deterministic BucketBatchSampler to limit batch padding.

Concept: line-dataset-and-bucketing. Requirements: FR-06. Tests: TC-13.
Decisions: D-53.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence

from torch.utils.data import Sampler

# Multiple-of-32 boundaries grounded in Concept 4 measured widths (UPTI median 584,
# UTRSet-Real median 628, p95 1040, max 1160) up to the 1600 px cap (D-53).
DEFAULT_WIDTH_BUCKETS: tuple[int, ...] = (
    128,
    256,
    384,
    512,
    640,
    768,
    896,
    1024,
    1280,
    1600,
)


def _validate_bucket_boundaries(bucket_boundaries: Sequence[int]) -> tuple[int, ...]:
    """Validate that bucket boundaries are non-empty, positive, and strictly increasing."""
    boundaries = tuple(bucket_boundaries)
    if not boundaries:
        raise ValueError("bucket_boundaries must not be empty")
    for boundary_index, boundary_width in enumerate(boundaries):
        if boundary_width < 1:
            raise ValueError(f"Bucket boundary must be >= 1, got {boundary_width}")
        if boundary_index > 0 and boundary_width <= boundaries[boundary_index - 1]:
            raise ValueError(
                f"bucket_boundaries must be strictly increasing, got {boundaries!r}"
            )
    return boundaries


def assign_width_bucket(
    scaled_width: int,
    bucket_boundaries: Sequence[int] = DEFAULT_WIDTH_BUCKETS,
) -> int:
    """Return the smallest bucket boundary ``>= scaled_width`` (TC-13, D-53).

    Args:
        scaled_width: Preprocessed unpadded line width at height 64.
        bucket_boundaries: Strictly increasing positive bucket upper bounds.

    Returns:
        Bucket width in pixels.

    Raises:
        ValueError: If ``scaled_width < 1``, boundaries are invalid, or
            ``scaled_width`` exceeds ``bucket_boundaries[-1]``.
    """
    if scaled_width < 1:
        raise ValueError(f"scaled_width must be >= 1, got {scaled_width}")
    boundaries = _validate_bucket_boundaries(bucket_boundaries)

    for boundary_width in boundaries:
        if scaled_width <= boundary_width:
            return boundary_width

    raise ValueError(
        f"scaled_width {scaled_width} exceeds largest bucket {boundaries[-1]}"
    )


def compute_padding_fraction(
    widths: Sequence[int],
    bucket_boundaries: Sequence[int] = DEFAULT_WIDTH_BUCKETS,
) -> float:
    """Compute overall fraction of padded width across ``widths`` under bucketing.

    Args:
        widths: Sequence of unpadded line widths.
        bucket_boundaries: Strictly increasing positive bucket upper bounds.

    Returns:
        Fraction in ``[0.0, 1.0)`` equal to ``sum(bucket - width) / sum(bucket)``.

    Raises:
        ValueError: If ``widths`` is empty or any width is invalid.
    """
    if not widths:
        raise ValueError("widths must not be empty")
    boundaries = _validate_bucket_boundaries(bucket_boundaries)

    total_padded_width = 0
    total_padding_added = 0
    for width in widths:
        bucket_width = assign_width_bucket(width, boundaries)
        total_padded_width += bucket_width
        total_padding_added += bucket_width - width

    return total_padding_added / total_padded_width


# CONCEPT: line-dataset-and-bucketing
class BucketBatchSampler(Sampler[list[int]]):
    """Yield mini-batches whose items all belong to the same width bucket (FR-06, TC-13).

    Attributes:
        widths: Unpadded scaled width per dataset index.
        batch_size: Maximum samples per batch.
        bucket_boundaries: Sorted bucket ceiling widths.
        shuffle: Whether to shuffle items within buckets and batch order each epoch.
        drop_last: If True, drops partial trailing batches inside each bucket.
        seed: Base random seed combined with epoch for reproducible shuffling.
    """

    def __init__(
        self,
        widths: Sequence[int],
        batch_size: int,
        *,
        bucket_boundaries: Sequence[int] = DEFAULT_WIDTH_BUCKETS,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
    ) -> None:
        """Initialise width-bucketed batch grouping without opening images.

        Args:
            widths: Precomputed scaled width for every dataset item.
            batch_size: Number of items per mini-batch (>= 1).
            bucket_boundaries: Strictly increasing bucket ceiling widths.
            shuffle: Shuffle within each bucket and shuffle yielded batches.
            drop_last: Drop trailing batches smaller than ``batch_size`` per bucket.
            seed: Base RNG seed for reproducible epoch shuffling.

        Raises:
            ValueError: If ``batch_size < 1`` or any width/boundary is invalid.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.boundaries = _validate_bucket_boundaries(bucket_boundaries)
        self.widths = list(widths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self._epoch = 0

        grouped_indices: dict[int, list[int]] = defaultdict(list)
        for item_index, item_width in enumerate(self.widths):
            bucket_width = assign_width_bucket(item_width, self.boundaries)
            grouped_indices[bucket_width].append(item_index)

        self._buckets: dict[int, list[int]] = dict(grouped_indices)

    def set_epoch(self, epoch: int) -> None:
        """Set epoch index used to seed deterministic per-epoch shuffling."""
        if epoch < 0:
            raise ValueError(f"epoch must be >= 0, got {epoch}")
        self._epoch = epoch

    def __len__(self) -> int:
        """Return exact total number of mini-batches yielded per epoch."""
        total_batches = 0
        for bucket_indices in self._buckets.values():
            item_count = len(bucket_indices)
            if self.drop_last:
                total_batches += item_count // self.batch_size
            else:
                total_batches += math.ceil(item_count / self.batch_size)
        return total_batches

    def __iter__(self) -> Iterator[list[int]]:
        """Yield lists of dataset indices grouped by width bucket."""
        epoch_rng = random.Random(self.seed + self._epoch)
        all_batches: list[list[int]] = []

        for bucket_width in sorted(self._buckets):
            bucket_indices = list(self._buckets[bucket_width])
            if self.shuffle:
                epoch_rng.shuffle(bucket_indices)

            for start_offset in range(0, len(bucket_indices), self.batch_size):
                batch_indices = bucket_indices[start_offset : start_offset + self.batch_size]
                if self.drop_last and len(batch_indices) < self.batch_size:
                    continue
                all_batches.append(batch_indices)

        if self.shuffle:
            epoch_rng.shuffle(all_batches)

        yield from all_batches
