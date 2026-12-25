"""Shared helpers for loading raw Urdu OCR dataset trees into manifests.

Concept: line-dataset-and-bucketing. Requirements: FR-05. Tests: TC-14.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from harf.data.manifest import ManifestEntry, ManifestSplit, build_manifest_entry
from harf.data.normalisation import IMAGE_FILE_EXTENSIONS, normalise_urdu_text
from harf.data.preprocessing import compute_scaled_width


def read_gt_image_text_pairs(ground_truth_path: Path) -> list[tuple[str, str]]:
    """Read ``(relative_image_path, raw_label)`` pairs from a ``gt.txt`` file.

    Supports both ``path<TAB>label`` and space-separated ``path label`` rows
    when the first token ends with an image extension.

    Args:
        ground_truth_path: Path to a dataset ``gt.txt`` file.

    Returns:
        List of ``(relative_image_path, raw_label)`` tuples in file order.

    Raises:
        FileNotFoundError: If ``ground_truth_path`` does not exist.
        ValueError: If a non-empty line cannot be parsed into path and label.
    """
    if not ground_truth_path.exists():
        raise FileNotFoundError(f"Ground-truth file not found: {ground_truth_path}")

    pairs: list[tuple[str, str]] = []
    with ground_truth_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            if "\t" in raw_line:
                rel_path, raw_label = raw_line.split("\t", maxsplit=1)
            else:
                parts = raw_line.split(maxsplit=1)
                if (
                    len(parts) != 2
                    or Path(parts[0]).suffix.lower() not in IMAGE_FILE_EXTENSIONS
                ):
                    raise ValueError(
                        f"Malformed gt.txt row at {ground_truth_path}:{line_number}: {raw_line!r}"
                    )
                rel_path, raw_label = parts
            pairs.append((rel_path.strip(), raw_label))
    return pairs


def load_gt_split_entries(
    *,
    split_directory: Path,
    source: str,
    split: ManifestSplit,
    relative_root: Path,
    font: str | None = None,
    domain: str | None = None,
    compute_widths: bool = True,
) -> list[ManifestEntry]:
    """Convert one ``gt.txt`` split folder into validated ``ManifestEntry`` objects.

    Args:
        split_directory: Folder containing ``gt.txt`` and relative image files.
        source: Dataset source identifier (e.g. ``"upti"``, ``"utrset_real"``).
        split: Target manifest split (``"train"``, ``"val"``, ``"test"``, ``"ood"``).
        relative_root: Root directory used to store relative ``image_path`` values.
        font: Optional font name metadata.
        domain: Optional domain tag metadata.
        compute_widths: If True, reads each image header to cache ``scaled_width``.

    Returns:
        List of validated ``ManifestEntry`` items (skipping rows empty after
        normalisation).

    Raises:
        FileNotFoundError: If ``gt.txt`` or any referenced image file is missing.
    """
    ground_truth_path = split_directory / "gt.txt"
    pairs = read_gt_image_text_pairs(ground_truth_path)
    entries: list[ManifestEntry] = []

    for row_index, (rel_image_path, raw_label) in enumerate(pairs):
        if not normalise_urdu_text(raw_label):
            continue

        absolute_image_path = split_directory / rel_image_path
        if not absolute_image_path.exists():
            raise FileNotFoundError(f"Missing dataset image: {absolute_image_path}")

        scaled_width: int | None = None
        if compute_widths:
            with Image.open(absolute_image_path) as image:
                scaled_width = compute_scaled_width(image.width, image.height)

        stored_path = absolute_image_path.relative_to(relative_root).as_posix()
        entries.append(
            build_manifest_entry(
                line_id=f"{source}_{split}_{row_index:06d}",
                image_path=stored_path,
                raw_text=raw_label,
                source=source,
                split=split,
                font=font,
                domain=domain,
                scaled_width=scaled_width,
            )
        )

    return entries
