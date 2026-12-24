"""Corpus loading, line chunking, deduplication, and hash-based splitting.

Concept: synthetic-line-rendering. Requirements: FR-03, NFR-11. Tests: TC-23.
Decisions: D-45.
"""

from __future__ import annotations

import gzip
import hashlib
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from harf.data.normalisation import normalise_urdu_text

DEFAULT_MIN_LINE_CHARS = 5
DEFAULT_MAX_LINE_CHARS = 120
DEFAULT_TRAIN_PERCENT = 85
DEFAULT_VAL_PERCENT = 5

# Split long paragraphs at Urdu or ASCII sentence/clause endings first so chunks
# remain natural phrases before falling back to word boundaries.
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[۔؟!،.?;])\s+")


@dataclass(frozen=True)
class CorpusLine:
    """One deduplicated, normalised corpus span assigned to a deterministic split.

    Attributes:
        text: Canonical normalised Urdu text span (5 to 120 characters by default).
        text_hash: Lowercase SHA-256 hex digest of ``text`` encoded as UTF-8.
        split: One of ``"train"``, ``"val"``, or ``"test"``.
    """

    text: str
    text_hash: str
    split: str


def compute_text_hash(normalised_text: str) -> str:
    """Compute the canonical SHA-256 hex digest for leakage-free split checks.

    Args:
        normalised_text: Already normalised Urdu text string.

    Returns:
        64-character lowercase hex SHA-256 digest of UTF-8 bytes.
    """
    return hashlib.sha256(normalised_text.encode("utf-8")).hexdigest()


def assign_split(
    text_hash: str,
    train_percent: int = DEFAULT_TRAIN_PERCENT,
    val_percent: int = DEFAULT_VAL_PERCENT,
) -> str:
    """Assign ``"train"``, ``"val"``, or ``"test"`` deterministically from ``text_hash``.

    Using the hash prefix guarantees that identical text always lands in the same
    split regardless of input file order (NFR-11).

    Args:
        text_hash: Hexadecimal SHA-256 digest string (at least 8 hex chars).
        train_percent: Percentage of hash buckets mapped to ``"train"``.
        val_percent: Percentage of hash buckets mapped to ``"val"``.

    Returns:
        Split label: ``"train"``, ``"val"``, or ``"test"``.

    Raises:
        ValueError: If percentages are out of range or sum above 100, or if
            ``text_hash`` is shorter than 8 hex characters.
    """
    if train_percent < 1 or val_percent < 0 or train_percent + val_percent >= 100:
        raise ValueError(
            f"Invalid split percentages: train={train_percent}, val={val_percent}"
        )
    if len(text_hash) < 8:
        raise ValueError(f"text_hash must be at least 8 hex characters, got {text_hash!r}")

    bucket_index = int(text_hash[:8], 16) % 100
    if bucket_index < train_percent:
        return "train"
    if bucket_index < train_percent + val_percent:
        return "val"
    return "test"


def _pack_words_into_spans(
    segment_text: str,
    min_chars: int,
    max_chars: int,
) -> list[str]:
    """Wrap one oversized segment into space-separated spans within ``max_chars``."""
    packed_spans: list[str] = []
    current_words: list[str] = []
    current_length = 0

    for word_token in segment_text.split():
        if len(word_token) > max_chars:
            # Flush existing phrase before slicing an abnormally long spaceless token.
            if current_words:
                flushed_span = " ".join(current_words)
                if len(flushed_span) >= min_chars:
                    packed_spans.append(flushed_span)
                current_words = []
                current_length = 0
            for start_offset in range(0, len(word_token), max_chars):
                token_slice = word_token[start_offset : start_offset + max_chars]
                if len(token_slice) >= min_chars:
                    packed_spans.append(token_slice)
            continue

        added_length = len(word_token) if not current_words else len(word_token) + 1
        if current_length + added_length <= max_chars:
            current_words.append(word_token)
            current_length += added_length
        else:
            flushed_span = " ".join(current_words)
            if len(flushed_span) >= min_chars:
                packed_spans.append(flushed_span)
            current_words = [word_token]
            current_length = len(word_token)

    if current_words:
        trailing_span = " ".join(current_words)
        if len(trailing_span) >= min_chars:
            packed_spans.append(trailing_span)

    return packed_spans


def chunk_line_to_spans(
    normalised_text: str,
    min_chars: int = DEFAULT_MIN_LINE_CHARS,
    max_chars: int = DEFAULT_MAX_LINE_CHARS,
) -> list[str]:
    """Split a normalised corpus line into line-sized spans within ``min_chars..max_chars``.

    Args:
        normalised_text: Already normalised Urdu string.
        min_chars: Minimum allowed span length (inclusive).
        max_chars: Maximum allowed span length (inclusive).

    Returns:
        List of spans each satisfying ``min_chars <= len(span) <= max_chars``.

    Raises:
        ValueError: If ``min_chars < 1`` or ``max_chars < min_chars``.
    """
    if min_chars < 1 or max_chars < min_chars:
        raise ValueError(f"Invalid length bounds: min={min_chars}, max={max_chars}")

    text_length = len(normalised_text)
    if text_length < min_chars:
        return []
    if text_length <= max_chars:
        return [normalised_text]

    spans: list[str] = []
    for segment in SENTENCE_SPLIT_PATTERN.split(normalised_text):
        cleaned_segment = segment.strip()
        if len(cleaned_segment) < min_chars:
            continue
        if len(cleaned_segment) <= max_chars:
            spans.append(cleaned_segment)
        else:
            spans.extend(_pack_words_into_spans(cleaned_segment, min_chars, max_chars))

    return spans


def read_corpus_lines(
    corpus_path: Path,
    max_raw_lines: int | None = None,
) -> Iterator[str]:
    """Stream raw text lines from a plain UTF-8 or ``.gz`` corpus file.

    Args:
        corpus_path: Path to a ``.txt`` or ``.gz`` file (one line per sentence).
        max_raw_lines: Optional cap on raw lines yielded (useful for sampling/tests).

    Yields:
        Raw line strings with trailing newline stripped.

    Raises:
        FileNotFoundError: If ``corpus_path`` does not exist.
    """
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_path}")

    open_fn = gzip.open if corpus_path.suffix.lower() == ".gz" else Path.open
    with open_fn(corpus_path, mode="rt", encoding="utf-8", errors="replace") as handle:
        for line_index, raw_line in enumerate(handle):
            if max_raw_lines is not None and line_index >= max_raw_lines:
                break
            yield raw_line.rstrip("\r\n")


# CONCEPT: synthetic-line-rendering
def prepare_corpus_splits(
    raw_lines: Iterable[str],
    *,
    min_chars: int = DEFAULT_MIN_LINE_CHARS,
    max_chars: int = DEFAULT_MAX_LINE_CHARS,
    train_percent: int = DEFAULT_TRAIN_PERCENT,
    val_percent: int = DEFAULT_VAL_PERCENT,
    max_unique_spans: int | None = None,
) -> dict[str, list[CorpusLine]]:
    """Normalise, chunk, deduplicate, and hash-split corpus lines (D-45).

    Args:
        raw_lines: Iterable of raw Unicode corpus lines.
        min_chars: Minimum span character count.
        max_chars: Maximum span character count.
        train_percent: Percentage of hash buckets assigned to ``"train"``.
        val_percent: Percentage of hash buckets assigned to ``"val"``.
        max_unique_spans: Optional cap on total unique spans collected.

    Returns:
        Dictionary mapping ``"train"``, ``"val"``, and ``"test"`` to lists of
        ``CorpusLine`` entries with zero ``text_hash`` overlap across splits.
    """
    if max_unique_spans is not None and max_unique_spans < 1:
        raise ValueError(f"max_unique_spans must be >= 1, got {max_unique_spans}")

    splits: dict[str, list[CorpusLine]] = {"train": [], "val": [], "test": []}
    seen_hashes: set[str] = set()
    total_collected = 0

    for raw_line in raw_lines:
        normalised_line = normalise_urdu_text(raw_line)
        for span_text in chunk_line_to_spans(
            normalised_line,
            min_chars=min_chars,
            max_chars=max_chars,
        ):
            text_hash = compute_text_hash(span_text)
            if text_hash in seen_hashes:
                continue
            seen_hashes.add(text_hash)
            split_name = assign_split(
                text_hash,
                train_percent=train_percent,
                val_percent=val_percent,
            )
            splits[split_name].append(
                CorpusLine(text=span_text, text_hash=text_hash, split=split_name)
            )
            total_collected += 1
            if max_unique_spans is not None and total_collected >= max_unique_spans:
                return splits

    return splits
