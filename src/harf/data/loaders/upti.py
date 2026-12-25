"""UPTI dataset loader producing canonical manifest entries.

Concept: line-dataset-and-bucketing. Requirements: FR-05. Tests: TC-14.
Decisions: D-17, D-51.
"""

from __future__ import annotations

from pathlib import Path

from harf.data.loaders import load_gt_split_entries
from harf.data.manifest import ManifestEntry, ManifestSplit


def resolve_upti_root(dataset_root: Path) -> Path:
    """Return the folder directly containing UPTI's ``data/`` and ``data_valid/`` dirs."""
    if (dataset_root / "data" / "gt.txt").exists():
        return dataset_root
    nested_root = dataset_root / "UPTI"
    if (nested_root / "data" / "gt.txt").exists():
        return nested_root
    raise FileNotFoundError(
        f"Could not locate UPTI data/gt.txt under {dataset_root} or {nested_root}"
    )


# CONCEPT: line-dataset-and-bucketing
def load_upti_manifests(
    dataset_root: Path,
    *,
    relative_root: Path | None = None,
    valid_split_name: ManifestSplit = "test",
    compute_widths: bool = True,
) -> dict[ManifestSplit, list[ManifestEntry]]:
    """Load raw UPTI ``data`` (train) and ``data_valid`` splits into manifests.

    UPTI ships two folders (``data/`` and ``data_valid/``). By default,
    ``data_valid`` maps to ``"test"`` for the fixed phase-run evaluation set (D-17).

    Args:
        dataset_root: Path to ``raw/upti`` or ``raw/upti/UPTI``.
        relative_root: Base path for stored ``image_path`` values; defaults to
            the resolved UPTI root.
        valid_split_name: Split label assigned to ``data_valid`` (default ``"test"``).
        compute_widths: If True, reads image headers to cache ``scaled_width``.

    Returns:
        Dictionary mapping ``"train"`` and ``valid_split_name`` to ``ManifestEntry`` lists.
    """
    upti_root = resolve_upti_root(dataset_root)
    base_root = relative_root if relative_root is not None else upti_root

    train_entries = load_gt_split_entries(
        split_directory=upti_root / "data",
        source="upti",
        split="train",
        relative_root=base_root,
        domain="news",
        compute_widths=compute_widths,
    )
    eval_entries = load_gt_split_entries(
        split_directory=upti_root / "data_valid",
        source="upti",
        split=valid_split_name,
        relative_root=base_root,
        domain="news",
        compute_widths=compute_widths,
    )

    return {"train": train_entries, valid_split_name: eval_entries}
