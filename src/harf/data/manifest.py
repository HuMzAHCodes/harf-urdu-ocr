"""Canonical JSONL dataset manifest schema, versioning, and leakage checks.

Concept: line-dataset-and-bucketing. Requirements: FR-05, NFR-11.
Tests: TC-14, TC-23. Decisions: D-51, D-56.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from harf.data.corpus import compute_text_hash
from harf.data.normalisation import normalise_urdu_text

ManifestSplit = Literal["train", "val", "test", "ood"]


# CONCEPT: line-dataset-and-bucketing
class ManifestEntry(BaseModel):
    """Validated record for one text-line image in a JSONL manifest (FR-05, TC-14).

    Carries the 10 frozen fields from the data design plus optional cached
    ``scaled_width`` so width bucketing builds batches without opening images (D-51).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    line_id: str = Field(min_length=1)
    image_path: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source: str = Field(min_length=1)
    split: ManifestSplit
    font: str | None = None
    font_size: int | None = Field(default=None, ge=1)
    writer_id: str | None = None
    domain: str | None = None
    text_hash: str = Field(min_length=64, max_length=64)
    scaled_width: int | None = Field(default=None, ge=1)

    @field_validator("text")
    @classmethod
    def _validate_text_is_normalised(cls, text_value: str) -> str:
        """Ensure manifest labels are already in canonical normalised form."""
        canonical_text = normalise_urdu_text(text_value)
        if not canonical_text:
            raise ValueError("Manifest text must not be empty after normalisation")
        if text_value != canonical_text:
            raise ValueError(
                f"Manifest text must already be normalised: {text_value!r} != {canonical_text!r}"
            )
        return text_value

    @model_validator(mode="after")
    def _validate_text_hash(self) -> ManifestEntry:
        """Verify ``text_hash`` matches SHA-256 of the normalised text."""
        expected_hash = compute_text_hash(self.text)
        if self.text_hash != expected_hash:
            raise ValueError(
                f"text_hash mismatch for line_id={self.line_id!r}: "
                f"{self.text_hash} != {expected_hash}"
            )
        return self


def build_manifest_entry(
    *,
    line_id: str,
    image_path: str,
    raw_text: str,
    source: str,
    split: ManifestSplit,
    font: str | None = None,
    font_size: int | None = None,
    writer_id: str | None = None,
    domain: str | None = None,
    scaled_width: int | None = None,
) -> ManifestEntry:
    """Normalise ``raw_text``, compute ``text_hash``, and return a ``ManifestEntry``.

    Args:
        line_id: Unique stable identifier for the line.
        image_path: Relative image path or shard reference (e.g. ``shard.tar#id.png``).
        raw_text: Raw label string before canonical normalisation.
        source: Dataset source tag (e.g. ``"upti"``, ``"utrset_real"``, ``"synthetic"``).
        split: One of ``"train"``, ``"val"``, ``"test"``, ``"ood"``.
        font: Optional font name for printed/synthetic lines.
        font_size: Optional point size where known.
        writer_id: Optional writer identifier for handwriting datasets.
        domain: Optional domain tag (news, literature, poetry, etc.).
        scaled_width: Optional preprocessed width at height 64 cached for bucketing.

    Returns:
        Validated ``ManifestEntry``.
    """
    normalised_text = normalise_urdu_text(raw_text)
    return ManifestEntry(
        line_id=line_id,
        image_path=image_path,
        text=normalised_text,
        source=source,
        split=split,
        font=font,
        font_size=font_size,
        writer_id=writer_id,
        domain=domain,
        text_hash=compute_text_hash(normalised_text),
        scaled_width=scaled_width,
    )


def compute_manifest_sha256(
    manifest_path: Path,
    *,
    short_length: int | None = None,
) -> str:
    """Compute the SHA-256 hex digest of a manifest JSONL file on disk.

    Args:
        manifest_path: Path to the JSONL manifest file.
        short_length: Optional prefix length (for example 12) for display logs.

    Returns:
        Hexadecimal SHA-256 digest (full 64 chars, or truncated to ``short_length``).

    Raises:
        FileNotFoundError: If ``manifest_path`` does not exist.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    hasher = hashlib.sha256()
    with manifest_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    return digest[:short_length] if short_length is not None else digest


def write_manifest(manifest_path: Path, entries: Iterable[ManifestEntry]) -> str:
    """Write validated ``ManifestEntry`` objects as UTF-8 JSONL and return its SHA-256.

    Args:
        manifest_path: Destination ``.jsonl`` path (parent directories created).
        entries: Sequence or iterable of ``ManifestEntry`` items.

    Returns:
        Full 64-character SHA-256 digest of the written file.
    """
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        for entry in entries:
            handle.write(entry.model_dump_json())
            handle.write("\n")
    return compute_manifest_sha256(manifest_path)


def read_manifest(manifest_path: Path) -> list[ManifestEntry]:
    """Load and validate all rows from a UTF-8 JSONL manifest file (TC-14).

    Args:
        manifest_path: Path to an existing ``.jsonl`` manifest file.

    Returns:
        List of validated ``ManifestEntry`` objects in file order.

    Raises:
        FileNotFoundError: If ``manifest_path`` does not exist.
        ValueError: If any line fails JSON decoding or Pydantic validation.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    entries: list[ManifestEntry] = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped_line = raw_line.strip()
            if not stripped_line:
                continue
            try:
                entries.append(ManifestEntry.model_validate_json(stripped_line))
            except Exception as error:
                raise ValueError(
                    f"Invalid manifest entry at {manifest_path}:{line_number}: {error}"
                ) from error
    return entries


def assert_no_text_leakage(
    train_entries: Iterable[ManifestEntry],
    eval_entries: Iterable[ManifestEntry],
) -> None:
    """Verify zero ``text_hash`` overlap between training and evaluation manifests (NFR-11).

    Args:
        train_entries: Entries belonging to training split(s).
        eval_entries: Entries belonging to validation or test split(s).

    Raises:
        ValueError: If any ``text_hash`` appears in both sets.
    """
    train_hashes = {entry.text_hash for entry in train_entries}
    eval_hashes = {entry.text_hash for entry in eval_entries}
    shared_hashes = train_hashes & eval_hashes
    if shared_hashes:
        raise ValueError(
            f"Text leakage detected: {len(shared_hashes)} shared text_hash value(s) "
            "between training and evaluation manifests"
        )


def filter_leaked_entries(
    train_entries: Iterable[ManifestEntry],
    eval_entries: Iterable[ManifestEntry],
) -> tuple[list[ManifestEntry], int]:
    """Remove training entries whose ``text_hash`` appears in ``eval_entries`` (D-56).

    Keeps evaluation splits untouched for benchmark comparability while guaranteeing
    zero train-to-test text leakage (NFR-11, TC-23).

    Args:
        train_entries: Candidate training manifest entries.
        eval_entries: Evaluation/test manifest entries whose hashes must be excluded.

    Returns:
        Tuple ``(filtered_train_entries, dropped_count)``.
    """
    eval_hashes = {entry.text_hash for entry in eval_entries}
    filtered_entries: list[ManifestEntry] = []
    dropped_count = 0

    for entry in train_entries:
        if entry.text_hash in eval_hashes:
            dropped_count += 1
            continue
        filtered_entries.append(entry)

    return filtered_entries, dropped_count
