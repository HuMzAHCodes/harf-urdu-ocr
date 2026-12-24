"""Canonical Urdu Unicode text normalisation pipeline.

Concept: urdu-text-normalisation. Requirements: FR-01. Tests: TC-01, TC-02.
Decisions: D-28 to D-33.
"""

import json
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

FOLD_TABLE_PATH = Path(__file__).with_name("fold_table.json")

# Letter presentation forms repaired via NFKC (D-28). Word ligatures in
# U+FDF0-U+FDFF stay outside these bounds so single-glyph ligatures do not expand.
LETTER_PRESENTATION_FORM_RANGES = (
    (0xFB50, 0xFDCF),
    (0xFE70, 0xFEFE),
)

# Invisible marks and tatweel removed regardless of Unicode category (D-30, D-31).
# Tatweel is category Lm rather than Cf, so explicit code points are required.
INVISIBLE_CHARACTERS = frozenset(
    {
        "\u061c",  # Arabic letter mark
        "\u0640",  # Tatweel (kashida)
        "\u200b",  # Zero-width space
        "\u200c",  # Zero-width non-joiner (D-31)
        "\u200d",  # Zero-width joiner
        "\u200e",  # Left-to-right mark
        "\u200f",  # Right-to-left mark
        "\u202a",  # Left-to-right embedding
        "\u202b",  # Right-to-left embedding
        "\u202c",  # Pop directional formatting
        "\u202d",  # Left-to-right override
        "\u202e",  # Right-to-left override
        "\u2066",  # Left-to-right isolate
        "\u2067",  # Right-to-left isolate
        "\u2068",  # First strong isolate
        "\u2069",  # Pop directional isolate
        "\ufeff",  # Byte-order mark
    }
)

# Optional diacritic stripping ranges for the secondary no-aerab CER (D-32).
# Hamza and maddah (U+0653-U+0655) are excluded because they form parts of letters.
DIACRITIC_RANGES = (
    (0x064B, 0x0652),
    (0x0656, 0x065F),
    (0x0670, 0x0670),
    (0x06D6, 0x06ED),
)


@dataclass(frozen=True)
class FoldTable:
    """Validated versioned fold rules loaded from ``fold_table.json``.

    Attributes:
        version: Positive integer version recorded in dataset manifests.
        single_character_map: Mapping from source code point ordinal to target string
            for ``str.translate``.
        sequence_rules: Ordered ``(source, target)`` pairs applied after NFC.
    """

    version: int
    single_character_map: dict[int, str]
    sequence_rules: tuple[tuple[str, str], ...]


@lru_cache(maxsize=4)
def load_fold_table(fold_table_path: Path = FOLD_TABLE_PATH) -> FoldTable:
    """Load and validate the versioned Urdu fold table from JSON.

    Args:
        fold_table_path: Path to the JSON fold table file.

    Returns:
        Validated ``FoldTable`` containing version, translation map, and sequence rules.

    Raises:
        FileNotFoundError: If ``fold_table_path`` does not exist.
        ValueError: If the version is invalid, rules are malformed, or any rule
            target also appears as a rule source (which would break idempotence).
    """
    raw_table = json.loads(fold_table_path.read_text(encoding="utf-8"))

    version = raw_table.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ValueError(f"Fold table version must be a positive integer, got {version!r}")

    single_rules = raw_table.get("single_character_rules", [])
    sequence_entries = raw_table.get("sequence_rules", [])

    single_sources: set[str] = set()
    single_targets: set[str] = set()
    translation_pairs: dict[str, str] = {}

    for rule_entry in single_rules:
        source_char = rule_entry["source"]
        target_char = rule_entry["target"]
        if len(source_char) != 1 or len(target_char) != 1:
            raise ValueError(
                f"Single-character rule must map 1 char to 1 char: {rule_entry!r}"
            )
        if source_char in single_sources:
            raise ValueError(f"Duplicate single-character source: {source_char!r}")
        single_sources.add(source_char)
        single_targets.add(target_char)
        translation_pairs[source_char] = target_char

    # Idempotence requires that no single-character fold output can trigger another fold.
    overlapping_chars = single_sources & single_targets
    if overlapping_chars:
        raise ValueError(
            f"Single-character fold targets must not also be sources: {overlapping_chars!r}"
        )

    sequence_rules: list[tuple[str, str]] = []
    sequence_targets: set[str] = set()
    for rule_entry in sequence_entries:
        source_sequence = rule_entry["source"]
        target_sequence = rule_entry["target"]
        if not source_sequence or not target_sequence:
            raise ValueError(f"Sequence rule source and target must be non-empty: {rule_entry!r}")
        sequence_rules.append((source_sequence, target_sequence))
        sequence_targets.add(target_sequence)

    for source_sequence, _ in sequence_rules:
        if source_sequence in sequence_targets:
            raise ValueError(
                f"Sequence fold target must not also be a sequence source: {source_sequence!r}"
            )

    return FoldTable(
        version=version,
        single_character_map=str.maketrans(translation_pairs),
        sequence_rules=tuple(sequence_rules),
    )


def _is_in_ranges(code_point: int, ranges: tuple[tuple[int, int], ...]) -> bool:
    """Return True when a Unicode ordinal falls within any inclusive range."""
    return any(range_start <= code_point <= range_end for range_start, range_end in ranges)


def _normalise_letter_presentation_forms(text: str) -> str:
    """Apply NFKC only to Arabic letter presentation forms (D-28)."""
    output_characters: list[str] = []
    for character in text:
        if _is_in_ranges(ord(character), LETTER_PRESENTATION_FORM_RANGES):
            output_characters.append(unicodedata.normalize("NFKC", character))
        else:
            output_characters.append(character)
    return "".join(output_characters)


def _strip_urdu_diacritics(text: str) -> str:
    """Remove optional aerab/diacritics while keeping hamza and maddah intact (D-32)."""
    return "".join(
        character
        for character in text
        if not _is_in_ranges(ord(character), DIACRITIC_RANGES)
    )


def _remove_invisible_marks(text: str) -> str:
    """Remove invisible formatting marks, tatweel, and non-whitespace controls (D-30)."""
    output_characters: list[str] = []
    for character in text:
        if character in INVISIBLE_CHARACTERS:
            continue
        # Non-whitespace control characters (category Cc) carry no visible glyph.
        if unicodedata.category(character) == "Cc" and not character.isspace():
            continue
        output_characters.append(character)
    return "".join(output_characters)


# CONCEPT: urdu-text-normalisation
def normalise_urdu_text(text: str, strip_diacritics: bool = False) -> str:
    """Convert any Urdu string into the single canonical representation.

    Runs the seven-step pipeline (D-28):
        1. NFKC on letter presentation forms only.
        2. NFC (composes Arabic yeh + hamza before yeh is folded).
        3. Single-character folds from ``fold_table.json``.
        4. NFC again (composes heh goal + hamza created by step 3).
        5. Sequence folds from ``fold_table.json`` (e.g. Urdu yeh + hamza -> ``ئ``).
           Optionally strips diacritics afterwards when ``strip_diacritics=True``.
        6. Remove invisible marks, tatweel, and non-whitespace controls.
        7. Collapse whitespace runs to single spaces and trim ends.

    Args:
        text: Raw Unicode Urdu string from a corpus, dataset label, or model output.
        strip_diacritics: If True, removes optional diacritics (D-32) for computing
            the secondary no-aerab CER while preserving hamza and maddah.

    Returns:
        Canonical normalised Urdu string.

    Raises:
        TypeError: If ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")

    fold_table = load_fold_table()

    # Step 1: repair PDF presentation forms without altering superscripts or word ligatures.
    normalised_text = _normalise_letter_presentation_forms(text)

    # Step 2: compose sequences such as Arabic yeh + hamza before single-character folding.
    normalised_text = unicodedata.normalize("NFC", normalised_text)

    # Step 3: apply single-character folds (Arabic look-alikes and Arabic-Indic digits).
    normalised_text = normalised_text.translate(fold_table.single_character_map)

    # Step 4: compose sequences unlocked by step 3 (e.g. folded heh goal + hamza -> U+06C2).
    normalised_text = unicodedata.normalize("NFC", normalised_text)

    # Step 5: apply sequence folds that Unicode NFC cannot compose (Urdu yeh + hamza).
    for source_sequence, target_sequence in fold_table.sequence_rules:
        normalised_text = normalised_text.replace(source_sequence, target_sequence)

    if strip_diacritics:
        normalised_text = _strip_urdu_diacritics(normalised_text)

    # Step 6: remove tatweel, ZWNJ, directional marks, BOM, and non-whitespace controls.
    normalised_text = _remove_invisible_marks(normalised_text)

    # Step 7: collapse any whitespace run (spaces, tabs, newlines, NBSP) and trim ends.
    return " ".join(normalised_text.split())
