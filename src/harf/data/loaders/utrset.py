"""UTRSet-Real dataset loader producing canonical manifest entries.

Concept: line-dataset-and-bucketing. Requirements: FR-05. Tests: TC-14.
Decisions: D-17, D-51, D-52.
"""

from __future__ import annotations

from pathlib import Path

from harf.data.loaders import load_gt_split_entries
from harf.data.manifest import ManifestEntry, ManifestSplit


def resolve_utrset_root(dataset_root: Path) -> Path:
    """Return the folder directly containing UTRSet-Real ``train/`` and ``test/`` dirs."""
    if (dataset_root / "train" / "gt.txt").exists():
        return dataset_root
    nested_root = dataset_root / "UTRSet-Real"
    if (nested_root / "train" / "gt.txt").exists():
        return nested_root
    raise FileNotFoundError(
        f"Could not locate UTRSet-Real train/gt.txt under {dataset_root} or {nested_root}"
    )


# CONCEPT: line-dataset-and-bucketing
def load_utrset_manifests(
    dataset_root: Path,
    *,
    relative_root: Path | None = None,
    compute_widths: bool = True,
) -> dict[ManifestSplit, list[ManifestEntry]]:
    """Load raw UTRSet-Real ``train`` and ``test`` splits into canonical manifests.

    Args:
        dataset_root: Path to ``raw/utrset_real`` or ``raw/utrset_real/UTRSet-Real``.
        relative_root: Base path for stored ``image_path`` values; defaults to
            the resolved UTRSet-Real root.
        compute_widths: If True, reads image headers to cache ``scaled_width``.

    Returns:
        Dictionary mapping ``"train"`` and ``"test"`` to ``ManifestEntry`` lists.
    """
    utrset_root = resolve_utrset_root(dataset_root)
    base_root = relative_root if relative_root is not None else utrset_root

    train_entries = load_gt_split_entries(
        split_directory=utrset_root / "train",
        source="utrset_real",
        split="train",
        relative_root=base_root,
        domain="books",
        compute_widths=compute_widths,
    )
    test_entries = load_gt_split_entries(
        split_directory=utrset_root / "test",
        source="utrset_real",
        split="test",
        relative_root=base_root,
        domain="books",
        compute_widths=compute_widths,
    )

    return {"train": train_entries, "test": test_entries}
