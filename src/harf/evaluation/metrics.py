"""Character Error Rate (CER), Word Error Rate (WER), and exact line accuracy.

Concept: error-rate-metrics. Requirements: FR-14. Tests: TC-08.
Decisions: D-32, D-57 to D-60.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from harf.data.normalisation import normalise_urdu_text


@dataclass(frozen=True)
class ErrorRateReport:
    """Corpus-level standard and no-aerab OCR error metrics (FR-14, D-32).

    Attributes:
        cer: Micro-averaged character error rate on canonical normalised strings.
        wer: Micro-averaged word error rate on whitespace-split normalised words.
        line_accuracy: Exact whole-line match fraction in ``[0.0, 1.0]``.
        no_aerab_cer: Micro-averaged CER after stripping optional diacritics (D-32).
        no_aerab_wer: Micro-averaged WER after stripping optional diacritics.
        no_aerab_line_accuracy: Exact line match fraction after stripping diacritics.
        total_lines: Number of evaluated lines.
        total_reference_characters: Sum of normalised reference character counts.
        total_reference_words: Sum of normalised reference word counts.
        total_character_edits: Total character-level Levenshtein edits (standard).
        total_word_edits: Total word-level Levenshtein edits (standard).
    """

    cer: float
    wer: float
    line_accuracy: float
    no_aerab_cer: float
    no_aerab_wer: float
    no_aerab_line_accuracy: float
    total_lines: int
    total_reference_characters: int
    total_reference_words: int
    total_character_edits: int
    total_word_edits: int


# CONCEPT: error-rate-metrics
def levenshtein_distance[ElementType](
    source: Sequence[ElementType],
    target: Sequence[ElementType],
) -> int:
    """Compute exact Levenshtein edit distance between two sequences (D-57).

    Uses two-row dynamic programming in ``O(min(len(source), len(target)))`` space.
    Works identically on character sequences (``str``) and word lists (``list[str]``).

    Args:
        source: First sequence (reference tokens or characters).
        target: Second sequence (predicted tokens or characters).

    Returns:
        Minimum number of substitutions, insertions, and deletions.
    """
    if len(source) < len(target):
        return levenshtein_distance(target, source)
    if not target:
        return len(source)

    previous_row = list(range(len(target) + 1))
    for source_index, source_item in enumerate(source, start=1):
        current_row = [source_index]
        for target_index, target_item in enumerate(target, start=1):
            substitution_delta = 0 if source_item == target_item else 1
            substitution_cost = previous_row[target_index - 1] + substitution_delta
            insertion_cost = current_row[target_index - 1] + 1
            deletion_cost = previous_row[target_index] + 1
            current_row.append(min(substitution_cost, insertion_cost, deletion_cost))
        previous_row = current_row

    return previous_row[-1]


def compute_line_cer(
    reference: str,
    prediction: str,
    *,
    strip_diacritics: bool = False,
) -> float:
    """Compute normalised character error rate for one ``(reference, prediction)`` pair.

    Args:
        reference: Ground-truth text string.
        prediction: Predicted text string.
        strip_diacritics: If True, computes the no-aerab line CER (D-32).

    Returns:
        Character edit distance divided by normalised reference length (``0.0``
        when both are empty, ``1.0`` when only the normalised reference is empty).
    """
    normalised_ref = normalise_urdu_text(reference, strip_diacritics=strip_diacritics)
    normalised_pred = normalise_urdu_text(prediction, strip_diacritics=strip_diacritics)

    if not normalised_ref:
        return 0.0 if not normalised_pred else 1.0

    return levenshtein_distance(normalised_ref, normalised_pred) / len(normalised_ref)


def _aggregate_error_rates(
    references: Sequence[str],
    predictions: Sequence[str],
    *,
    strip_diacritics: bool,
) -> tuple[float, float, float, int, int, int, int]:
    """Compute micro-averaged CER, WER, line accuracy, and edit totals."""
    total_char_edits = 0
    total_ref_chars = 0
    total_word_edits = 0
    total_ref_words = 0
    exact_matches = 0

    for raw_reference, raw_prediction in zip(references, predictions, strict=True):
        normalised_ref = normalise_urdu_text(raw_reference, strip_diacritics=strip_diacritics)
        normalised_pred = normalise_urdu_text(raw_prediction, strip_diacritics=strip_diacritics)

        if normalised_ref == normalised_pred:
            exact_matches += 1

        total_char_edits += levenshtein_distance(normalised_ref, normalised_pred)
        total_ref_chars += len(normalised_ref)

        ref_words = normalised_ref.split()
        pred_words = normalised_pred.split()
        total_word_edits += levenshtein_distance(ref_words, pred_words)
        total_ref_words += len(ref_words)

    if total_ref_chars == 0 or total_ref_words == 0:
        raise ValueError(
            "Total normalised reference length must be positive when computing corpus metrics"
        )

    line_count = len(references)
    cer = total_char_edits / total_ref_chars
    wer = total_word_edits / total_ref_words
    line_accuracy = exact_matches / line_count
    return (
        cer,
        wer,
        line_accuracy,
        total_ref_chars,
        total_ref_words,
        total_char_edits,
        total_word_edits,
    )


def compute_error_rates(
    references: Sequence[str],
    predictions: Sequence[str],
) -> ErrorRateReport:
    """Compute corpus-level standard and no-aerab OCR metrics (FR-14, TC-08).

    Normalises every reference and prediction via ``normalise_urdu_text`` before
    scoring (AI_MEMORY Rule 25), then computes micro-averaged CER, WER, and exact
    line accuracy both with diacritics kept and with diacritics stripped (D-32).

    Args:
        references: Non-empty sequence of ground-truth line strings.
        predictions: Sequence of predicted line strings matching ``references``.

    Returns:
        ``ErrorRateReport`` with standard and no-aerab metrics and totals.

    Raises:
        ValueError: If sequences are empty, differ in length, or all normalised
            references are empty (D-59).
    """
    if not references:
        raise ValueError("Cannot compute error rates on an empty dataset")
    if len(references) != len(predictions):
        raise ValueError(
            f"references and predictions length mismatch: "
            f"{len(references)} != {len(predictions)}"
        )

    (
        cer,
        wer,
        line_accuracy,
        total_ref_chars,
        total_ref_words,
        total_char_edits,
        total_word_edits,
    ) = _aggregate_error_rates(references, predictions, strip_diacritics=False)

    no_aerab_cer, no_aerab_wer, no_aerab_line_accuracy, *_ = _aggregate_error_rates(
        references,
        predictions,
        strip_diacritics=True,
    )

    return ErrorRateReport(
        cer=cer,
        wer=wer,
        line_accuracy=line_accuracy,
        no_aerab_cer=no_aerab_cer,
        no_aerab_wer=no_aerab_wer,
        no_aerab_line_accuracy=no_aerab_line_accuracy,
        total_lines=len(references),
        total_reference_characters=total_ref_chars,
        total_reference_words=total_ref_words,
        total_character_edits=total_char_edits,
        total_word_edits=total_word_edits,
    )
