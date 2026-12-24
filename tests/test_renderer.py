"""Tests for corpus chunking/splitting and deterministic Urdu line rendering.

Concept: synthetic-line-rendering. Requirements: FR-03, NFR-11.
Tests: TC-04, TC-05, TC-06, TC-23.
"""

import gzip
from pathlib import Path

import numpy as np
import pytest

from harf.data.corpus import (
    assign_split,
    chunk_line_to_spans,
    compute_text_hash,
    prepare_corpus_splits,
    read_corpus_lines,
)
from harf.data.renderer import RenderConfig, is_raqm_available, render_line

REQUIRES_RAQM = pytest.mark.skipif(
    not is_raqm_available(),
    reason="Pillow libraqm shaping not available on this platform (D-42)",
)


def test_read_corpus_lines_supports_txt_and_gzip(fixtures_directory: Path, tmp_path: Path):
    sample_path = fixtures_directory / "corpus_sample.txt"
    plain_lines = list(read_corpus_lines(sample_path))
    assert len(plain_lines) == 8

    gzip_path = tmp_path / "sample.txt.gz"
    with gzip.open(gzip_path, mode="wt", encoding="utf-8") as handle:
        handle.write("\n".join(plain_lines) + "\n")

    gzip_lines = list(read_corpus_lines(gzip_path, max_raw_lines=3))
    assert gzip_lines == plain_lines[:3]


def test_chunk_line_to_spans_respects_length_bounds():
    assert chunk_line_to_spans("اب", min_chars=5, max_chars=120) == []

    long_paragraph = " ".join(["\u0627\u0631\u062f\u0648"] * 40)
    spans = chunk_line_to_spans(long_paragraph, min_chars=5, max_chars=40)
    assert len(spans) >= 4
    assert all(5 <= len(span) <= 40 for span in spans)


def test_prepare_corpus_splits_deduplicates_and_has_zero_hash_leakage(
    fixtures_directory: Path,
):
    """TC-23 / NFR-11: identical normalised text never leaks across train/val/test."""
    raw_lines = list(read_corpus_lines(fixtures_directory / "corpus_sample.txt"))
    # Repeat with an Arabic-variant duplicate that normalises to the same canonical string.
    raw_lines_with_duplicate = [*raw_lines, "\u06a9\u062a\u0627\u0628 \u06c1\u06d2\u06d4"]

    splits = prepare_corpus_splits(
        raw_lines_with_duplicate,
        min_chars=5,
        max_chars=120,
        train_percent=60,
        val_percent=20,
    )

    train_hashes = {entry.text_hash for entry in splits["train"]}
    val_hashes = {entry.text_hash for entry in splits["val"]}
    test_hashes = {entry.text_hash for entry in splits["test"]}

    assert train_hashes.isdisjoint(val_hashes)
    assert train_hashes.isdisjoint(test_hashes)
    assert val_hashes.isdisjoint(test_hashes)

    all_entries = [*splits["train"], *splits["val"], *splits["test"]]
    assert all(entry.text_hash == compute_text_hash(entry.text) for entry in all_entries)
    assert all(5 <= len(entry.text) <= 120 for entry in all_entries)


def test_corpus_validation_errors():
    with pytest.raises(ValueError, match="Invalid split percentages"):
        assign_split("01234567", train_percent=90, val_percent=15)
    with pytest.raises(ValueError, match="Invalid length bounds"):
        chunk_line_to_spans("\u06a9\u062a\u0627\u0628 \u06c1\u06d2", min_chars=20, max_chars=10)


def test_render_line_raises_when_raqm_missing_or_font_missing(tmp_path: Path):
    if not is_raqm_available():
        with pytest.raises(RuntimeError, match="raqm"):
            render_line("\u06a9\u062a\u0627\u0628", tmp_path / "any.ttf")
    else:
        with pytest.raises(FileNotFoundError, match="Font file not found"):
            render_line("\u06a9\u062a\u0627\u0628", tmp_path / "missing.ttf")


@REQUIRES_RAQM
def test_renderer_outputs_valid_grayscale_image_with_ink(fixtures_directory: Path):
    """TC-04: renderer returns a grayscale image containing dark ink on light paper."""
    font_path = fixtures_directory / "NotoNastaliqUrdu.ttf"
    sample_line = (
        "\u067e\u0627\u06a9\u0633\u062a\u0627\u0646 "
        "\u0632\u0646\u062f\u06c1 \u0628\u0627\u062f"
    )
    line_image = render_line(sample_line, font_path, seed=7)

    assert line_image.mode == "L"
    assert line_image.width > 20
    assert line_image.height > 20

    pixel_array = np.asarray(line_image)
    # Dark ink pixels must be clearly darker than the bright paper background.
    assert int(pixel_array.min()) < int(pixel_array.max()) - 50


@REQUIRES_RAQM
def test_renderer_is_deterministic_per_text_font_and_seed(fixtures_directory: Path):
    """TC-05: identical (text, font, seed) yields identical pixel arrays."""
    font_path = fixtures_directory / "NotoNastaliqUrdu.ttf"
    sample_text = "\u06a9\u062a\u0627\u0628 \u06c1\u06d2"

    first_image = render_line(sample_text, font_path, seed=42)
    second_image = render_line(sample_text, font_path, seed=42)
    different_seed_image = render_line(sample_text, font_path, seed=99)

    assert np.array_equal(np.asarray(first_image), np.asarray(second_image))
    assert (
        first_image.size != different_seed_image.size
        or not np.array_equal(np.asarray(first_image), np.asarray(different_seed_image))
    )


@REQUIRES_RAQM
def test_shaping_joins_urdu_letters_narrower_than_separated_letters(
    fixtures_directory: Path,
):
    """TC-06: joined Urdu word renders narrower than its isolated letters."""
    font_path = fixtures_directory / "NotoNastaliqUrdu.ttf"
    fixed_config = RenderConfig(
        min_font_size=36,
        max_font_size=36,
        stroke_widths=(0,),
        min_padding_x=10,
        max_padding_x=10,
        min_padding_y=10,
        max_padding_y=10,
        max_blur_radius=0.0,
        max_noise_std=0.0,
    )

    joined_word = "\u067e\u0627\u06a9\u0633\u062a\u0627\u0646"
    separated_letters = "\u067e \u0627 \u06a9 \u0633 \u062a \u0627 \u0646"

    joined_image = render_line(joined_word, font_path, seed=0, config=fixed_config)
    separated_image = render_line(separated_letters, font_path, seed=0, config=fixed_config)

    assert joined_image.width < separated_image.width
