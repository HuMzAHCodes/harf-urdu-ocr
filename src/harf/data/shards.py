"""WebDataset-style .tar shard writer and reader for pre-rendered synthetic lines.

Concept: line-dataset-and-bucketing. Requirements: FR-03, FR-05, NFR-10.
Decisions: D-46, D-54.
"""

from __future__ import annotations

import io
import tarfile
from collections.abc import Callable, Sequence
from pathlib import Path

from PIL import Image

from harf.data.corpus import CorpusLine
from harf.data.manifest import ManifestEntry, ManifestSplit, build_manifest_entry
from harf.data.preprocessing import compute_scaled_width
from harf.data.renderer import RenderConfig, render_line

TAR_MEMBER_SEPARATOR = "#"


def parse_shard_image_path(image_path: str) -> tuple[str, str] | None:
    """Split ``<tar_path>#<member_name>`` if ``image_path`` references a ``.tar`` shard.

    Args:
        image_path: Stored manifest ``image_path`` string.

    Returns:
        ``(relative_tar_path, member_name)`` tuple, or None for plain file paths.
    """
    if TAR_MEMBER_SEPARATOR not in image_path:
        return None
    tar_path, member_name = image_path.split(TAR_MEMBER_SEPARATOR, maxsplit=1)
    return tar_path, member_name


def load_shard_image(
    tar_path: Path,
    member_name: str,
    *,
    tar_cache: dict[Path, tarfile.TarFile] | None = None,
) -> Image.Image:
    """Load one grayscale image directly from a ``.tar`` shard without unpacking to disk.

    Args:
        tar_path: Path to the ``.tar`` shard archive.
        member_name: Member filename inside the archive (e.g. ``syn_train_000000.png``).
        tar_cache: Optional per-worker cache mapping ``tar_path`` to an open ``TarFile``.

    Returns:
        Loaded grayscale (``"L"``) PIL image.

    Raises:
        FileNotFoundError: If ``tar_path`` does not exist.
        KeyError: If ``member_name`` is missing from the archive.
    """
    if not tar_path.exists():
        raise FileNotFoundError(f"Shard archive not found: {tar_path}")

    if tar_cache is not None:
        tar_handle = tar_cache.get(tar_path)
        if tar_handle is None:
            tar_handle = tarfile.open(tar_path, mode="r")
            tar_cache[tar_path] = tar_handle
        extracted = tar_handle.extractfile(member_name)
        if extracted is None:
            raise KeyError(f"Member {member_name!r} is not a regular file in {tar_path}")
        image_bytes = extracted.read()
    else:
        with tarfile.open(tar_path, mode="r") as tar_handle:
            extracted = tar_handle.extractfile(member_name)
            if extracted is None:
                raise KeyError(f"Member {member_name!r} is not a regular file in {tar_path}")
            image_bytes = extracted.read()

    with Image.open(io.BytesIO(image_bytes)) as opened_image:
        return opened_image.convert("L")


def _add_bytes_to_tar(
    tar_handle: tarfile.TarFile,
    member_name: str,
    payload: bytes,
) -> None:
    """Write an in-memory byte buffer as a regular file inside ``tar_handle``."""
    tar_info = tarfile.TarInfo(name=member_name)
    tar_info.size = len(payload)
    tar_handle.addfile(tar_info, io.BytesIO(payload))


# CONCEPT: line-dataset-and-bucketing
def write_synthetic_shards(
    corpus_lines: Sequence[CorpusLine],
    font_paths: Sequence[Path],
    shards_dir: Path,
    *,
    relative_root: Path,
    lines_per_shard: int = 2000,
    seed: int = 0,
    shard_prefix: str = "synthetic",
    render_config: RenderConfig | None = None,
    render_fn: Callable[..., Image.Image] = render_line,
) -> list[ManifestEntry]:
    """Render ``corpus_lines`` into sequential ``.tar`` shards and return manifest entries.

    Each shard stores ``<line_id>.png`` and ``<line_id>.json`` per sample (D-46, D-54).
    Manifest entries store ``image_path`` as ``<rel_tar_path>#<line_id>.png``.

    Args:
        corpus_lines: Sequence of deduplicated ``CorpusLine`` records.
        font_paths: Training or evaluation font files to cycle across lines.
        shards_dir: Destination directory for ``.tar`` shard files.
        relative_root: Root directory (usually ``data_root``) used for relative paths.
        lines_per_shard: Maximum number of lines packed into each ``.tar`` archive.
        seed: Base random seed incremented deterministically per line.
        shard_prefix: Prefix for shard filenames (e.g. ``synthetic_00000.tar``).
        render_config: Optional ``RenderConfig`` overrides passed to ``render_fn``.
        render_fn: Rendering callable (defaults to ``render_line``; injectable in tests).

    Returns:
        List of validated ``ManifestEntry`` objects referencing the written shards.

    Raises:
        ValueError: If ``font_paths`` is empty or ``lines_per_shard < 1``.
    """
    if not font_paths:
        raise ValueError("font_paths must contain at least one font file")
    if lines_per_shard < 1:
        raise ValueError(f"lines_per_shard must be >= 1, got {lines_per_shard}")

    shards_dir.mkdir(parents=True, exist_ok=True)
    all_entries: list[ManifestEntry] = []
    if not corpus_lines:
        return all_entries

    font_count = len(font_paths)
    for shard_index, start_offset in enumerate(range(0, len(corpus_lines), lines_per_shard)):
        chunk = corpus_lines[start_offset : start_offset + lines_per_shard]
        tar_path = shards_dir / f"{shard_prefix}_{shard_index:05d}.tar"
        relative_tar_path = tar_path.relative_to(relative_root).as_posix()

        with tarfile.open(tar_path, mode="w") as tar_handle:
            for offset_in_shard, corpus_line in enumerate(chunk):
                global_index = start_offset + offset_in_shard
                font_path = font_paths[(seed + global_index) % font_count]
                line_seed = seed + global_index

                rendered_image = render_fn(
                    corpus_line.text,
                    font_path,
                    seed=line_seed,
                    config=render_config,
                )
                scaled_width = compute_scaled_width(
                    rendered_image.width,
                    rendered_image.height,
                )
                line_split: ManifestSplit = corpus_line.split  # type: ignore[assignment]
                line_id = f"syn_{line_split}_{global_index:07d}"
                png_member = f"{line_id}.png"
                json_member = f"{line_id}.json"

                entry = build_manifest_entry(
                    line_id=line_id,
                    image_path=f"{relative_tar_path}{TAR_MEMBER_SEPARATOR}{png_member}",
                    raw_text=corpus_line.text,
                    source="synthetic",
                    split=line_split,
                    font=font_path.stem,
                    domain="corpus",
                    scaled_width=scaled_width,
                )

                png_buffer = io.BytesIO()
                rendered_image.save(png_buffer, format="PNG")
                _add_bytes_to_tar(tar_handle, png_member, png_buffer.getvalue())
                _add_bytes_to_tar(
                    tar_handle,
                    json_member,
                    entry.model_dump_json().encode("utf-8"),
                )
                all_entries.append(entry)

    return all_entries
