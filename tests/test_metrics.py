"""Tests for CER, WER, line accuracy, and no-aerab metrics.

Concept: error-rate-metrics. Requirements: FR-14. Tests: TC-08.
"""

import pytest

from harf.evaluation.metrics import (
    compute_error_rates,
    compute_line_cer,
    levenshtein_distance,
)


def test_levenshtein_distance_known_sequences():
    assert levenshtein_distance("", "") == 0
    assert levenshtein_distance("abc", "") == 3
    assert levenshtein_distance("", "abc") == 3
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance(["one", "two", "three"], ["one", "four", "three"]) == 1


@pytest.mark.parametrize(
    ("reference", "prediction", "expected_cer", "expected_wer", "expected_acc"),
    [
        # Identical
        (
            "\u06a9\u062a\u0627\u0628 \u06c1\u06d2",
            "\u06a9\u062a\u0627\u0628 \u06c1\u06d2",
            0.0,
            0.0,
            1.0,
        ),
        # One character substitution in a 7-char, 2-word line -> 1/7 CER, 1/2 WER
        (
            "\u06a9\u062a\u0627\u0628 \u06c1\u06d2",
            "\u06a9\u062a\u0628\u0628 \u06c1\u06d2",
            1 / 7,
            0.5,
            0.0,
        ),
        # One character insertion in a 4-char, 1-word line -> 1/4 CER, 1/1 WER
        ("\u06a9\u062a\u0627\u0628", "\u06a9\u062a\u0633\u0627\u0628", 0.25, 1.0, 0.0),
        # One character deletion in a 4-char, 1-word line -> 1/4 CER, 1/1 WER
        ("\u06a9\u062a\u0627\u0628", "\u06a9\u062a\u0628", 0.25, 1.0, 0.0),
        # Empty prediction -> 7/7 CER, 2/2 WER
        ("\u06a9\u062a\u0627\u0628 \u06c1\u06d2", "", 1.0, 1.0, 0.0),
    ],
)
def test_cer_wer_line_accuracy_hand_made_cases(
    reference: str,
    prediction: str,
    expected_cer: float,
    expected_wer: float,
    expected_acc: float,
):
    """TC-08: CER, WER, and line accuracy match exact hand-calculated values."""
    report = compute_error_rates([reference], [prediction])

    assert report.cer == pytest.approx(expected_cer)
    assert report.wer == pytest.approx(expected_wer)
    assert report.line_accuracy == pytest.approx(expected_acc)


def test_metrics_are_micro_averaged_across_corpus():
    """TC-08 (D-58): total edits divided by total reference units, not line-mean."""
    # Line 1: 4 chars, 2 edits (50% line CER); Line 2: 16 chars, 0 edits (0% line CER).
    # Micro CER = 2 / 20 = 0.10 (macro average would be 0.25).
    references = ["abcd", "efghijklmnopqrst"]
    predictions = ["abxy", "efghijklmnopqrst"]

    report = compute_error_rates(references, predictions)
    assert report.total_lines == 2
    assert report.total_reference_characters == 20
    assert report.total_character_edits == 2
    assert report.cer == pytest.approx(0.10)
    assert report.wer == pytest.approx(0.50)
    assert report.line_accuracy == pytest.approx(0.50)


def test_metrics_normalise_urdu_variants_before_comparing():
    """D-57: Arabic look-alikes, invisibles, and extra whitespace incur 0 error."""
    references = ["\u06a9\u062a\u0627\u0628 \u06c1\u06d2 \u0626 \u0624 \u06f4"]
    predictions = [
        "  \u0643\u062a\u0627\u0628\u200c \u0640 \u0647\u06d2   "
        "\u06cc\u0654 \u0648\u0674 \u0664 "
    ]

    report = compute_error_rates(references, predictions)
    assert report.cer == 0.0
    assert report.wer == 0.0
    assert report.line_accuracy == 1.0


def test_no_aerab_cer_strips_diacritics_but_keeps_hamza_and_maddah():
    """D-32 / TC-08: diacritic-only mismatch zeroes in no_aerab_cer; hamza/maddah stay."""
    # Reference has zabar + zer + pesh; prediction omits diacritics -> 0 no-aerab error.
    ref_with_aerab = "\u0627\u064f\u0631\u062f\u064f\u0648 \u0632\u064e\u0628\u0627\u0646"
    pred_plain = "\u0627\u0631\u062f\u0648 \u0632\u0628\u0627\u0646"

    report = compute_error_rates([ref_with_aerab], [pred_plain])
    assert report.cer > 0.0
    assert report.line_accuracy == 0.0
    assert report.no_aerab_cer == 0.0
    assert report.no_aerab_wer == 0.0
    assert report.no_aerab_line_accuracy == 1.0

    # Hamza/maddah errors (آ vs ا) must remain counted in no_aerab_cer too (D-32).
    hamza_report = compute_error_rates(["\u0622\u0626"], ["\u0627\u06cc"])
    assert hamza_report.no_aerab_cer == pytest.approx(1.0)


def test_empty_reference_handling_and_validation_errors():
    """D-59: single-line helper handles empty safely; corpus metrics guard empty refs."""
    assert compute_line_cer("", "") == 0.0
    assert compute_line_cer("", "abc") == 1.0
    assert compute_line_cer("abcd", "ab") == pytest.approx(0.5)

    with pytest.raises(ValueError, match="empty dataset"):
        compute_error_rates([], [])
    with pytest.raises(ValueError, match="length mismatch"):
        compute_error_rates(["a"], ["a", "b"])
    with pytest.raises(ValueError, match="must be positive"):
        compute_error_rates(["   \u200c "], ["abc"])
