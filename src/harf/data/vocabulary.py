"""Fixed character vocabulary and canonical encode/decode mapping.

Concept: character-vocabulary. Requirements: FR-02. Tests: TC-03.
Decisions: D-37 to D-41.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

from harf.data.normalisation import load_fold_table, normalise_urdu_text

BLANK_TOKEN = "<blank>"
PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"

# Special token IDs 0..4 are fixed so CTC (blank=0) and attention decoders share
# one vocabulary table across every phase (D-37).
SPECIAL_TOKENS = (BLANK_TOKEN, PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)
BLANK_ID = 0
PAD_ID = 1
BOS_ID = 2
EOS_ID = 3
UNK_ID = 4

# Decoding <unk> emits U+FFFD so CER counts one honest substitution error (D-40).
UNK_DECODE_SYMBOL = "\ufffd"

# Core Urdu letters, digits, space, and Urdu punctuation are never pruned by
# min_frequency even when building from smaller corpus samples (D-39).
PROTECTED_URDU_CORE_CHARACTERS = frozenset(
    " "
    "آأؤإئابپتٹثجچحخدڈذرڑزژسشصضطظعغفقکگلمنںوہۂۃھءیےۓ"
    "۰۱۲۳۴۵۶۷۸۹"
    "0123456789"
    "۔،؛؟"
)


# CONCEPT: character-vocabulary
class CharacterVocabulary:
    """Bidirectional mapping between normalised Unicode characters and class IDs.

    Attributes:
        tokens: Ordered tuple of all vocabulary tokens, starting with
            ``SPECIAL_TOKENS`` at IDs 0..4 followed by characters sorted by
            code point (plus any appended v2 characters).
        version: Positive integer vocabulary version.
        fold_table_version: Version of ``fold_table.json`` used when building.
        min_frequency: Frequency threshold applied when building from a corpus.
        corpus_line_count: Number of corpus lines used to build the vocabulary.
        unknown_line_count: Number of corpus lines containing dropped rare symbols.
        dropped_rare_counts: Mapping from pruned rare character to corpus count.
    """

    blank_id: int = BLANK_ID
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    unk_id: int = UNK_ID

    def __init__(
        self,
        tokens: Sequence[str],
        *,
        version: int = 1,
        fold_table_version: int = 2,
        min_frequency: int = 20,
        corpus_line_count: int = 0,
        unknown_line_count: int = 0,
        dropped_rare_counts: dict[str, int] | None = None,
    ) -> None:
        """Initialise and validate a character vocabulary.

        Args:
            tokens: Full ordered token sequence starting with ``SPECIAL_TOKENS``.
            version: Positive integer vocabulary version.
            fold_table_version: Version of the normalisation fold table used.
            min_frequency: Frequency threshold used during construction.
            corpus_line_count: Number of source lines processed.
            unknown_line_count: Source lines affected by rare-character pruning.
            dropped_rare_counts: Optional counts of pruned rare characters.

        Raises:
            ValueError: If special tokens are missing/misordered, tokens duplicate,
                non-special tokens are not single characters, or version < 1.
        """
        token_tuple = tuple(tokens)
        if version < 1:
            raise ValueError(f"Vocabulary version must be >= 1, got {version}")
        if min_frequency < 1:
            raise ValueError(f"min_frequency must be >= 1, got {min_frequency}")
        if len(token_tuple) < len(SPECIAL_TOKENS) or token_tuple[:5] != SPECIAL_TOKENS:
            raise ValueError(
                f"Vocabulary must start with {SPECIAL_TOKENS!r}, got {token_tuple[:5]!r}"
            )
        if len(set(token_tuple)) != len(token_tuple):
            raise ValueError("Vocabulary contains duplicate tokens")
        for character_token in token_tuple[len(SPECIAL_TOKENS) :]:
            if len(character_token) != 1:
                raise ValueError(
                    f"Non-special vocabulary token must be a single char: {character_token!r}"
                )

        self.tokens = token_tuple
        self.version = version
        self.fold_table_version = fold_table_version
        self.min_frequency = min_frequency
        self.corpus_line_count = corpus_line_count
        self.unknown_line_count = unknown_line_count
        self.dropped_rare_counts = dict(dropped_rare_counts or {})
        self._token_to_id: dict[str, int] = {
            token: token_index for token_index, token in enumerate(self.tokens)
        }

    def __len__(self) -> int:
        """Return total number of vocabulary classes including special tokens."""
        return len(self.tokens)

    @property
    def size(self) -> int:
        """Return total number of vocabulary classes including special tokens."""
        return len(self.tokens)

    def encode(self, text: str, add_bos_eos: bool = False) -> list[int]:
        """Normalise ``text`` and convert every character to its vocabulary ID.

        Args:
            text: Input Unicode text string.
            add_bos_eos: If True, wraps the encoded IDs with ``bos_id`` and ``eos_id``.

        Returns:
            List of integer token IDs.

        Raises:
            TypeError: If ``text`` is not a ``str``.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")

        # Normalise inside encode so raw look-alikes never map to <unk> silently (D-38).
        normalised_text = normalise_urdu_text(text)
        token_ids = [
            self._token_to_id.get(character, self.unk_id) for character in normalised_text
        ]
        if add_bos_eos:
            return [self.bos_id, *token_ids, self.eos_id]
        return token_ids

    def decode(
        self,
        token_ids: Sequence[int],
        strip_special: bool = True,
        stop_at_eos: bool = True,
    ) -> str:
        """Convert integer token IDs back into a Unicode string.

        Args:
            token_ids: Sequence of integer vocabulary IDs.
            strip_special: If True, omits ``<blank>``, ``<pad>``, ``<bos>``, and ``<eos>``.
            stop_at_eos: When ``strip_special`` is True, stops decoding at the first
                ``<eos>`` token so trailing decoder tokens are ignored.

        Returns:
            Decoded string, with ``<unk>`` rendered as the ``U+FFFD`` replacement char.

        Raises:
            ValueError: If any token ID is outside ``0 .. len(self) - 1``.
        """
        output_parts: list[str] = []
        vocabulary_size = len(self.tokens)

        for raw_token_id in token_ids:
            token_id = int(raw_token_id)
            if token_id < 0 or token_id >= vocabulary_size:
                raise ValueError(
                    f"Token id {token_id} out of range [0, {vocabulary_size - 1}]"
                )
            if strip_special:
                if stop_at_eos and token_id == self.eos_id:
                    break
                if token_id in (self.blank_id, self.pad_id, self.bos_id, self.eos_id):
                    continue
            if token_id == self.unk_id:
                output_parts.append(UNK_DECODE_SYMBOL)
            else:
                output_parts.append(self.tokens[token_id])

        return "".join(output_parts)

    def extend(self, new_texts: Iterable[str]) -> CharacterVocabulary:
        """Return a new vocabulary appending unseen characters from ``new_texts``.

        Existing token IDs ``0 .. len(self) - 1`` remain unchanged so v1 weights
        transfer into v2 without re-indexing (D-41).

        Args:
            new_texts: Iterable of strings whose normalised characters may be added.

        Returns:
            New ``CharacterVocabulary`` with ``version + 1`` and new characters
            appended in sorted Unicode code-point order.
        """
        unseen_characters: set[str] = set()
        for raw_text in new_texts:
            normalised_text = normalise_urdu_text(raw_text)
            for character in normalised_text:
                if character not in self._token_to_id:
                    unseen_characters.add(character)

        appended_characters = tuple(sorted(unseen_characters, key=ord))
        return CharacterVocabulary(
            tokens=(*self.tokens, *appended_characters),
            version=self.version + 1,
            fold_table_version=load_fold_table().version,
            min_frequency=self.min_frequency,
            corpus_line_count=self.corpus_line_count,
            unknown_line_count=self.unknown_line_count,
            dropped_rare_counts=self.dropped_rare_counts,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialise vocabulary tokens and provenance metadata to a dictionary."""
        return {
            "version": self.version,
            "fold_table_version": self.fold_table_version,
            "min_frequency": self.min_frequency,
            "corpus_line_count": self.corpus_line_count,
            "unknown_line_count": self.unknown_line_count,
            "dropped_rare_counts": self.dropped_rare_counts,
            "tokens": list(self.tokens),
        }

    def save(self, vocabulary_path: Path) -> None:
        """Save vocabulary and provenance metadata to a UTF-8 JSON file.

        Args:
            vocabulary_path: Destination JSON file path (parent dirs created).
        """
        vocabulary_path.parent.mkdir(parents=True, exist_ok=True)
        vocabulary_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, vocabulary_path: Path) -> CharacterVocabulary:
        """Load and validate a ``CharacterVocabulary`` from a JSON file.

        Args:
            vocabulary_path: Path to a JSON file created by ``save()``.

        Returns:
            Loaded ``CharacterVocabulary`` instance.

        Raises:
            FileNotFoundError: If ``vocabulary_path`` does not exist.
            ValueError: If the JSON structure or token list is invalid.
        """
        payload = json.loads(vocabulary_path.read_text(encoding="utf-8"))
        version = payload.get("version")
        fold_table_version = payload.get("fold_table_version")
        min_frequency = payload.get("min_frequency")
        corpus_line_count = payload.get("corpus_line_count", 0)
        unknown_line_count = payload.get("unknown_line_count", 0)
        dropped_rare_counts = payload.get("dropped_rare_counts", {})
        tokens = payload.get("tokens")

        if not isinstance(version, int) or isinstance(version, bool):
            raise ValueError(f"Invalid vocabulary version: {version!r}")
        if not isinstance(fold_table_version, int) or isinstance(fold_table_version, bool):
            raise ValueError(f"Invalid fold_table_version: {fold_table_version!r}")
        if not isinstance(min_frequency, int) or isinstance(min_frequency, bool):
            raise ValueError(f"Invalid min_frequency: {min_frequency!r}")
        if not isinstance(tokens, list):
            raise ValueError("Vocabulary JSON 'tokens' must be a list")

        return cls(
            tokens=tokens,
            version=version,
            fold_table_version=fold_table_version,
            min_frequency=min_frequency,
            corpus_line_count=corpus_line_count,
            unknown_line_count=unknown_line_count,
            dropped_rare_counts={str(key): int(val) for key, val in dropped_rare_counts.items()},
        )


def build_vocabulary(
    texts: Iterable[str],
    *,
    min_frequency: int = 20,
    protected_characters: frozenset[str] = PROTECTED_URDU_CORE_CHARACTERS,
) -> CharacterVocabulary:
    """Build a canonical ``CharacterVocabulary`` from corpus text lines.

    Every line is normalised via ``normalise_urdu_text`` first. Characters
    appearing at least ``min_frequency`` times (or listed in
    ``protected_characters``) are kept and sorted by Unicode code point (D-37, D-39).

    Args:
        texts: Iterable of text lines from the training corpus.
        min_frequency: Minimum corpus frequency for non-protected characters.
        protected_characters: Characters kept regardless of frequency.

    Returns:
        Constructed ``CharacterVocabulary`` with build provenance recorded.

    Raises:
        ValueError: If ``min_frequency < 1`` or ``texts`` yields no lines.
    """
    if min_frequency < 1:
        raise ValueError(f"min_frequency must be >= 1, got {min_frequency}")

    normalised_lines: list[str] = []
    character_counts: Counter[str] = Counter()

    for raw_line in texts:
        normalised_line = normalise_urdu_text(raw_line)
        normalised_lines.append(normalised_line)
        character_counts.update(normalised_line)

    if not normalised_lines:
        raise ValueError("Cannot build vocabulary from an empty corpus")

    kept_characters: set[str] = set(protected_characters)
    dropped_rare_counts: dict[str, int] = {}

    for character, count in character_counts.items():
        if character in protected_characters or count >= min_frequency:
            kept_characters.add(character)
        else:
            dropped_rare_counts[character] = count

    # Count how many corpus lines contain at least one pruned symbol (FR-02).
    dropped_character_set = set(dropped_rare_counts)
    unknown_line_count = 0
    if dropped_character_set:
        for normalised_line in normalised_lines:
            if any(character in dropped_character_set for character in normalised_line):
                unknown_line_count += 1

    sorted_characters = tuple(sorted(kept_characters, key=ord))
    sorted_dropped = dict(
        sorted(dropped_rare_counts.items(), key=lambda item: (-item[1], ord(item[0])))
    )

    return CharacterVocabulary(
        tokens=(*SPECIAL_TOKENS, *sorted_characters),
        version=1,
        fold_table_version=load_fold_table().version,
        min_frequency=min_frequency,
        corpus_line_count=len(normalised_lines),
        unknown_line_count=unknown_line_count,
        dropped_rare_counts=sorted_dropped,
    )


def audit_vocabulary_coverage(
    vocabulary: CharacterVocabulary,
    texts: Iterable[str],
) -> tuple[int, int, dict[str, int]]:
    """Measure how many lines and characters fall outside ``vocabulary``.

    Args:
        vocabulary: Frozen ``CharacterVocabulary`` to evaluate against.
        texts: Iterable of text lines (each normalised before lookup).

    Returns:
        Tuple ``(total_lines, lines_with_unk, unseen_character_counts)``.
    """
    total_lines = 0
    lines_with_unk = 0
    unseen_counts: Counter[str] = Counter()

    for raw_text in texts:
        total_lines += 1
        normalised_text = normalise_urdu_text(raw_text)
        encoded_ids = vocabulary.encode(normalised_text)
        if vocabulary.unk_id in encoded_ids:
            lines_with_unk += 1
            for character, token_id in zip(normalised_text, encoded_ids, strict=True):
                if token_id == vocabulary.unk_id:
                    unseen_counts[f"U+{ord(character):04X} ({character})"] += 1

    return total_lines, lines_with_unk, dict(unseen_counts.most_common())
