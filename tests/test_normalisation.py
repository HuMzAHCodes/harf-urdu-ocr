"""Tests for the canonical Urdu Unicode normalisation pipeline.

Concept: urdu-text-normalisation. Requirements: FR-01. Tests: TC-01, TC-02.
"""

import json
from pathlib import Path

import pytest

from harf.data.normalisation import (
    FOLD_TABLE_PATH,
    audit_normalisation_on_labels,
    load_fold_table,
    normalise_urdu_text,
    read_tab_separated_labels,
)


def test_fold_table_loads_with_version_and_disjoint_targets():
    fold_table = load_fold_table()
    raw_table = json.loads(FOLD_TABLE_PATH.read_text(encoding="utf-8"))

    assert fold_table.version >= 1
    assert raw_table["version"] == fold_table.version
    assert len(raw_table["single_character_rules"]) >= 1
    assert len(raw_table["sequence_rules"]) >= 1

    single_sources = {rule_entry["source"] for rule_entry in raw_table["single_character_rules"]}
    single_targets = {rule_entry["target"] for rule_entry in raw_table["single_character_rules"]}
    assert single_sources.isdisjoint(single_targets)


def test_load_fold_table_rejects_overlapping_target_and_source(tmp_path: Path):
    bad_table_path = tmp_path / "bad_fold_table.json"
    bad_table_path.write_text(
        json.dumps(
            {
                "version": 1,
                "single_character_rules": [
                    {"source": "\u064a", "target": "\u06cc", "reason": "test"},
                    {"source": "\u06cc", "target": "\u0649", "reason": "cycle"},
                ],
                "sequence_rules": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must not also be sources"):
        load_fold_table(bad_table_path)


def test_single_character_fold_table_rules_applied():
    """TC-01: every single-character rule in fold_table.json maps source to target."""
    raw_table = json.loads(FOLD_TABLE_PATH.read_text(encoding="utf-8"))

    for rule_entry in raw_table["single_character_rules"]:
        source_character = rule_entry["source"]
        expected_target = rule_entry["target"]
        assert normalise_urdu_text(source_character) == expected_target


def test_sequence_rule_folds_urdu_yeh_plus_hamza():
    """TC-01: Urdu yeh + hamza above composes into yeh with hamza above."""
    urdu_yeh_plus_hamza = "\u06cc\u0654"
    assert normalise_urdu_text(urdu_yeh_plus_hamza) == "\u0626"


def test_nfc_runs_before_and_after_folding():
    """TC-01: order of NFC steps handles both Arabic yeh + hamza and heh + hamza."""
    arabic_yeh_plus_hamza = "\u064a\u0654"
    arabic_heh_plus_hamza = "\u0647\u0654"

    # NFC before folding composes U+064A U+0654 -> U+0626 directly.
    assert normalise_urdu_text(arabic_yeh_plus_hamza) == "\u0626"
    # Folding U+0647 -> U+06C1 unlocks NFC composition U+06C1 U+0654 -> U+06C2.
    assert normalise_urdu_text(arabic_heh_plus_hamza) == "\u06c2"


def test_high_hamza_folds_and_composes_with_preceding_letters():
    """TC-01 (D-35): high hamza (U+0674) folds to U+0654 and composes."""
    assert normalise_urdu_text("\u0648\u0674") == "\u0624"  # waw -> ؤ
    assert normalise_urdu_text("\u06c1\u0674") == "\u06c2"  # heh goal -> ۂ
    assert normalise_urdu_text("\u06cc\u0674") == "\u0626"  # Urdu yeh -> ئ
    assert normalise_urdu_text("\u06d2\u0674") == "\u06d3"  # yeh barree -> ۓ


@pytest.mark.parametrize(
    "sample_text",
    [
        "",
        "   \t\n\u00a0  ",
        "\u0643\u062a\u0627\u0628 \u0640 \u06c1\u06d2\u200c \u0664",
        "\ufef3\ufb8f \u064a\u0654 \u06cc\u0654 \u0647\u0654 \ufdfa \u00b2",
        "\ufeff\u200e\u200f\u061c\u202a\u2066\u0627\u064f\u0631\u062f\u064f\u0648\u06d4",
        "1234567890 \u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669",
    ],
)
def test_normalisation_is_idempotent(sample_text: str):
    """TC-02: normalising twice equals normalising once."""
    normalised_once = normalise_urdu_text(sample_text)
    normalised_twice = normalise_urdu_text(normalised_once)
    assert normalised_twice == normalised_once

    stripped_once = normalise_urdu_text(sample_text, strip_diacritics=True)
    stripped_twice = normalise_urdu_text(stripped_once, strip_diacritics=True)
    assert stripped_twice == stripped_once


def test_nfkc_limited_to_letter_presentation_forms():
    # Letter presentation forms U+FEF3 (Arabic yeh medial) and U+FB8F (keheh initial) repair.
    assert normalise_urdu_text("\ufef3\ufb8f") == "\u06cc\u06a9"
    # Word ligatures (U+FDFA) stay single symbols; non-Arabic compatibility chars stay intact.
    assert normalise_urdu_text("\ufdfa \ufdf2 \u00b2 \uff21") == "\ufdfa \ufdf2 \u00b2 \uff21"


def test_invisible_marks_tatweel_and_controls_are_removed():
    raw_with_invisibles = (
        "\ufeff\u061c\u06a9\u0640\u062a\u200b\u0627\u200c\u0628\u200d"
        "\u200e\u200f\u202a\u202e\u2066\u2069\x00\x1b"
    )
    assert normalise_urdu_text(raw_with_invisibles) == "\u06a9\u062a\u0627\u0628"


def test_punctuation_is_preserved_as_written():
    urdu_and_latin_punctuation = "\u06d4 \u060c \u061f . , ?"
    assert normalise_urdu_text(urdu_and_latin_punctuation) == urdu_and_latin_punctuation


def test_arabic_indic_digits_fold_to_urdu_while_western_digits_stay():
    raw_digits = "\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669 0123456789"
    expected_digits = "\u06f0\u06f1\u06f2\u06f3\u06f4\u06f5\u06f6\u06f7\u06f8\u06f9 0123456789"
    assert normalise_urdu_text(raw_digits) == expected_digits


def test_diacritic_stripping_preserves_hamza_and_maddah():
    # Diacritics (zabar, zer, pesh, shadda, superscript alef) on separate letters, plus آ and ئ.
    text_with_diacritics = "\u0622\u0626\u064e\u0628\u0650\u062a\u064f\u0645\u0651\u0627\u0670"

    assert normalise_urdu_text(text_with_diacritics, strip_diacritics=False) == text_with_diacritics
    assert (
        normalise_urdu_text(text_with_diacritics, strip_diacritics=True)
        == "\u0622\u0626\u0628\u062a\u0645\u0627"
    )
    # Isolated hamza above (U+0654) and maddah (U+0653) are also never stripped.
    assert normalise_urdu_text("\u0653\u0654", strip_diacritics=True) == "\u0653\u0654"


def test_whitespace_runs_collapse_and_ends_trim():
    messy_whitespace = "  \t\n\u00a0\u06a9\u062a\u0627\u0628   \t\u00a0 \u06c1\u06d2\n\r  "
    assert normalise_urdu_text(messy_whitespace) == "\u06a9\u062a\u0627\u0628 \u06c1\u06d2"


def test_non_string_input_raises_type_error():
    with pytest.raises(TypeError, match="must be a str"):
        normalise_urdu_text(123)  # type: ignore[arg-type]


def test_read_tab_separated_labels_parses_gt_file(tmp_path: Path):
    gt_file_path = tmp_path / "gt.txt"
    gt_file_path.write_text(
        "test/0.png\t\u06a9\u062a\u0627\u0628\n\ntest/1.jpg  \u06c1\u06d2 \n",
        encoding="utf-8",
    )

    assert read_tab_separated_labels(gt_file_path) == [
        "\u06a9\u062a\u0627\u0628",
        "\u06c1\u06d2 ",
    ]


def test_read_tab_separated_labels_rejects_malformed_row(tmp_path: Path):
    bad_gt_path = tmp_path / "bad_gt.txt"
    bad_gt_path.write_text("not_an_image_path no_tab_here\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected tab separator"):
        read_tab_separated_labels(bad_gt_path)


def test_audit_normalisation_on_labels_counts_steps_rules_and_unexpected():
    sample_labels = [
        "\u06a9\u062a\u0627\u0628",  # already canonical
        "\u0643\u062a\u0627\u0628 \u0640 \u06cc\u0654\u200c \u0664 ",  # fold + seq + inv + ws
        "\ufef3\u00b2",  # presentation form + unexpected superscript 2
    ]

    report = audit_normalisation_on_labels(sample_labels)

    assert report.total_labels == 3
    assert report.labels_changed == 2
    assert report.step_label_counts["presentation_forms"] == 1
    # Both label 2 (Arabic kaf/digit) and label 3 (NFKC \ufef3 -> \u064a) trigger step 3.
    assert report.step_label_counts["single_character_fold"] == 2
    assert report.step_label_counts["sequence_fold"] == 1
    assert report.step_label_counts["invisible_marks"] == 1
    assert report.step_label_counts["whitespace"] == 1
    assert report.single_rule_label_counts["U+0643->U+06A9"] == 1
    assert report.single_rule_label_counts["U+064A->U+06CC"] == 1
    assert report.single_rule_label_counts["U+0664->U+06F4"] == 1
    assert report.sequence_rule_label_counts["\u06cc\u0654->\u0626"] == 1
    assert report.unexpected_character_counts == {"U+00B2 (\u00b2)": 1}
