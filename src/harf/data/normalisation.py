"""Canonical Urdu Unicode text normalisation pipeline and label audit helpers.

Concept: urdu-text-normalisation. Requirements: FR-01. Tests: TC-01, TC-02.
Decisions: D-28 to D-33.
"""

import json
import unicodedata
from collections import Counter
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

# Baseline expected characters after Urdu normalisation, used by the live audit
# to highlight any remaining unusual code points that may need a new fold rule.
# Diacritics kept per D-32 and Urdu takhallus (U+0614) are included as expected.
EXPECTED_URDU_CORE_CHARACTERS = frozenset(
    " "
    "آأؤإئابپتٹثجچحخدڈذرڑزژسشصضطظعغفقکگلمنںوہۂۃھءیےۓ"
    "۰۱۲۳۴۵۶۷۸۹"
    "0123456789"
    "۔،؛؟!.,;:'\"()-/\u2018\u2019\u201c\u201d"
    "\u0614\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0657\u0670"
)

IMAGE_FILE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})


@dataclass(frozen=True)
class FoldTable:
    """Validated versioned fold rules loaded from ``fold_table.json``.

    Attributes:
        version: Positive integer version recorded in dataset manifests.
        single_character_rules: Ordered ``(source, target)`` single-char rules.
        single_character_map: Mapping from source code point ordinal to target string
            for ``str.translate``.
        sequence_rules: Ordered ``(source, target)`` pairs applied after NFC.
    """

    version: int
    single_character_rules: tuple[tuple[str, str], ...]
    single_character_map: dict[int, str]
    sequence_rules: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class NormalisationAuditReport:
    """Summary of what the normalisation pipeline changed across a set of labels.

    Attributes:
        total_labels: Number of labels inspected.
        labels_changed: Number of labels whose normalised text differs from raw.
        step_label_counts: Count of labels changed by each pipeline step.
        single_rule_label_counts: Count of labels containing each single-char source
            at step 3, keyed as ``"U+XXXX->U+YYYY"``.
        sequence_rule_label_counts: Count of labels matching each sequence rule at
            step 5, keyed as ``"<source>-><target>"``.
        unexpected_character_counts: Counts of normalised characters outside
            ``EXPECTED_URDU_CORE_CHARACTERS``, keyed as ``"U+XXXX (<char>)"``.
    """

    total_labels: int
    labels_changed: int
    step_label_counts: dict[str, int]
    single_rule_label_counts: dict[str, int]
    sequence_rule_label_counts: dict[str, int]
    unexpected_character_counts: dict[str, int]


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

    single_entries = raw_table.get("single_character_rules", [])
    sequence_entries = raw_table.get("sequence_rules", [])

    single_sources: set[str] = set()
    single_targets: set[str] = set()
    single_rules: list[tuple[str, str]] = []
    translation_pairs: dict[str, str] = {}

    for rule_entry in single_entries:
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
        single_rules.append((source_char, target_char))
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
        single_character_rules=tuple(single_rules),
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


def _apply_sequence_rules(text: str, sequence_rules: tuple[tuple[str, str], ...]) -> str:
    """Replace multi-character sequences that Unicode NFC cannot compose (D-29)."""
    updated_text = text
    for source_sequence, target_sequence in sequence_rules:
        updated_text = updated_text.replace(source_sequence, target_sequence)
    return updated_text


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
    normalised_text = _apply_sequence_rules(normalised_text, fold_table.sequence_rules)

    if strip_diacritics:
        normalised_text = _strip_urdu_diacritics(normalised_text)

    # Step 6: remove tatweel, ZWNJ, directional marks, BOM, and non-whitespace controls.
    normalised_text = _remove_invisible_marks(normalised_text)

    # Step 7: collapse any whitespace run (spaces, tabs, newlines, NBSP) and trim ends.
    return " ".join(normalised_text.split())


def read_tab_separated_labels(ground_truth_path: Path) -> list[str]:
    """Read raw label strings from a ``gt.txt`` dataset file.

    Lines normally use ``path<TAB>label``. A small number of rows in real datasets
    (such as UTRSet-Real) separate the image path and label with spaces instead,
    so whitespace splitting is accepted when the first token is an image filename.

    Args:
        ground_truth_path: Path to a ``gt.txt`` file.

    Returns:
        List of raw label strings in file order (empty lines skipped).

    Raises:
        FileNotFoundError: If ``ground_truth_path`` does not exist.
        ValueError: If a non-empty line has neither a tab separator nor a leading
            image path followed by whitespace and label text.
    """
    labels: list[str] = []
    for line_number, raw_line in enumerate(
        ground_truth_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not raw_line.strip():
            continue
        if "\t" in raw_line:
            _, label_text = raw_line.split("\t", maxsplit=1)
        else:
            whitespace_parts = raw_line.split(maxsplit=1)
            if (
                len(whitespace_parts) != 2
                or Path(whitespace_parts[0]).suffix.lower() not in IMAGE_FILE_EXTENSIONS
            ):
                raise ValueError(
                    f"Expected tab separator at {ground_truth_path}:{line_number}, "
                    f"got {raw_line!r}"
                )
            _, label_text = whitespace_parts
        labels.append(label_text)
    return labels


def _format_code_point_pair(source_char: str, target_char: str) -> str:
    """Format a single-character rule key with explicit Unicode code points."""
    return f"U+{ord(source_char):04X}->U+{ord(target_char):04X}"


def audit_normalisation_on_labels(labels: list[str]) -> NormalisationAuditReport:
    """Measure how many labels each normalisation step and rule changes.

    Intended for the Concept 1 live check on real datasets (such as UPTI and
    UTRSet-Real) to log rule hit counts and spot uncovered characters.

    Args:
        labels: Sequence of raw Unicode label strings.

    Returns:
        ``NormalisationAuditReport`` with per-step, per-rule, and uncovered
        character counts.
    """
    fold_table = load_fold_table()
    step_counts: Counter[str] = Counter(
        {
            "presentation_forms": 0,
            "nfc_before_fold": 0,
            "single_character_fold": 0,
            "nfc_after_fold": 0,
            "sequence_fold": 0,
            "invisible_marks": 0,
            "whitespace": 0,
        }
    )
    single_rule_counts: Counter[str] = Counter(
        {
            _format_code_point_pair(source_char, target_char): 0
            for source_char, target_char in fold_table.single_character_rules
        }
    )
    sequence_rule_counts: Counter[str] = Counter(
        {
            f"{source_sequence}->{target_sequence}": 0
            for source_sequence, target_sequence in fold_table.sequence_rules
        }
    )
    unexpected_characters: Counter[str] = Counter()
    labels_changed = 0

    for raw_label in labels:
        step_1 = _normalise_letter_presentation_forms(raw_label)
        if step_1 != raw_label:
            step_counts["presentation_forms"] += 1

        step_2 = unicodedata.normalize("NFC", step_1)
        if step_2 != step_1:
            step_counts["nfc_before_fold"] += 1

        for source_char, target_char in fold_table.single_character_rules:
            if source_char in step_2:
                single_rule_counts[_format_code_point_pair(source_char, target_char)] += 1
        step_3 = step_2.translate(fold_table.single_character_map)
        if step_3 != step_2:
            step_counts["single_character_fold"] += 1

        step_4 = unicodedata.normalize("NFC", step_3)
        if step_4 != step_3:
            step_counts["nfc_after_fold"] += 1

        for source_sequence, target_sequence in fold_table.sequence_rules:
            if source_sequence in step_4:
                sequence_rule_counts[f"{source_sequence}->{target_sequence}"] += 1
        step_5 = _apply_sequence_rules(step_4, fold_table.sequence_rules)
        if step_5 != step_4:
            step_counts["sequence_fold"] += 1

        step_6 = _remove_invisible_marks(step_5)
        if step_6 != step_5:
            step_counts["invisible_marks"] += 1

        step_7 = " ".join(step_6.split())
        if step_7 != step_6:
            step_counts["whitespace"] += 1

        if step_7 != raw_label:
            labels_changed += 1

        for character in step_7:
            if character not in EXPECTED_URDU_CORE_CHARACTERS:
                unexpected_characters[f"U+{ord(character):04X} ({character})"] += 1

    return NormalisationAuditReport(
        total_labels=len(labels),
        labels_changed=labels_changed,
        step_label_counts=dict(step_counts),
        single_rule_label_counts=dict(single_rule_counts),
        sequence_rule_label_counts=dict(sequence_rule_counts),
        unexpected_character_counts=dict(unexpected_characters.most_common()),
    )
