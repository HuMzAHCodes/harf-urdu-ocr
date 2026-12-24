"""Tests for the fixed character vocabulary and encode/decode mapping.

Concept: character-vocabulary. Requirements: FR-02. Tests: TC-03.
"""

import json
from pathlib import Path

import pytest

from harf.data.normalisation import load_fold_table, normalise_urdu_text
from harf.data.vocabulary import (
    BLANK_ID,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    SPECIAL_TOKENS,
    UNK_DECODE_SYMBOL,
    UNK_ID,
    CharacterVocabulary,
    audit_vocabulary_coverage,
    build_vocabulary,
)


def test_special_token_ids_and_code_point_ordering():
    corpus_lines = [
        "\u06a9\u062a\u0627\u0628 \u06c1\u06d2",
        "\u0632\u0646\u062f\u06af\u06cc \u062e\u0648\u0628\u0635\u0648\u0631\u062a "
        "\u06c1\u06d2\u06d4",
    ]
    vocabulary = build_vocabulary(corpus_lines, min_frequency=1)

    assert vocabulary.tokens[:5] == SPECIAL_TOKENS
    assert vocabulary.blank_id == BLANK_ID == 0
    assert vocabulary.pad_id == PAD_ID == 1
    assert vocabulary.bos_id == BOS_ID == 2
    assert vocabulary.eos_id == EOS_ID == 3
    assert vocabulary.unk_id == UNK_ID == 4

    character_tokens = vocabulary.tokens[5:]
    assert list(character_tokens) == sorted(character_tokens, key=ord)
    assert vocabulary.size == len(vocabulary) == len(vocabulary.tokens)


def test_encode_decode_round_trip_on_corpus_lines():
    """TC-03: encode then decode returns the same normalised string."""
    corpus_lines = [
        "\u067e\u0634\u0627\u0648\u0631\u060c \u0628\u0646\u0648\u06ba "
        "(\u0646\u0645\u0627\u0626\u0646\u062f\u06c1) \u06f2\u06f0\u06f2\u06f6\u06d4",
        "\u06af\u06be\u0646\u0627\u0624\u0646\u0627 \u062f\u0631\u06cc\u0627\u0624\u06ba "
        "\u06a9\u0627 \u067e\u0627\u0646\u06cc!",
        "\u0627\u064f\u0631\u062f\u064f\u0648 \u0632\u0628\u0627\u0646 \u0645\u06cc\u06ba "
        "123 \u0627\u0644\u0641\u0627\u0638 \u06c1\u06cc\u06ba\u061f",
    ]
    vocabulary = build_vocabulary(corpus_lines, min_frequency=1)

    for raw_line in corpus_lines:
        expected_text = normalise_urdu_text(raw_line)
        encoded_ids = vocabulary.encode(expected_text)
        assert vocabulary.decode(encoded_ids) == expected_text


def test_encode_normalises_raw_arabic_variants_before_lookup():
    canonical_sample = "\u06a9\u062a\u0627\u0628 \u06c1\u06d2 \u0626 \u0624 \u06f4"
    vocabulary = build_vocabulary([canonical_sample], min_frequency=1)
    raw_variant_text = (
        "\u0643\u062a\u0627\u0628 \u0640 \u0647\u06d2\u200c "
        "\u064a\u0654 \u0648\u0674 \u0664"
    )

    encoded_ids = vocabulary.encode(raw_variant_text)
    assert vocabulary.unk_id not in encoded_ids
    assert vocabulary.decode(encoded_ids) == canonical_sample


def test_bos_eos_wrapping_and_stop_at_eos_decoding():
    vocabulary = build_vocabulary(["\u06a9\u062a\u0627\u0628"], min_frequency=1)

    wrapped_ids = vocabulary.encode("\u06a9\u062a\u0627\u0628", add_bos_eos=True)
    assert wrapped_ids[0] == vocabulary.bos_id
    assert wrapped_ids[-1] == vocabulary.eos_id
    assert vocabulary.decode(wrapped_ids) == "\u06a9\u062a\u0627\u0628"

    # Trailing tokens after <eos> (such as another letter or pad) are ignored.
    first_letter_id = wrapped_ids[1]
    ids_with_trailing_junk = [*wrapped_ids, first_letter_id, vocabulary.pad_id]
    assert vocabulary.decode(ids_with_trailing_junk) == "\u06a9\u062a\u0627\u0628"
    assert (
        vocabulary.decode(ids_with_trailing_junk, strip_special=True, stop_at_eos=False)
        == "\u06a9\u062a\u0627\u0628\u06a9"
    )


def test_min_frequency_prunes_rare_symbols_while_protecting_urdu_core():
    corpus_lines = [
        "\u0698\u0627\u0644\u06c1 @",  # rare Urdu letter ژ (protected) + 1x '@' (dropped)
        "\u06a9\u062a\u0627\u0628 *",  # '*' seen twice -> kept at min_frequency=2
        "\u06c1\u06d2 *",
        "\u0628\u0627\u062a ~",  # 1x '~' -> dropped
    ]
    vocabulary = build_vocabulary(corpus_lines, min_frequency=2)

    assert "\u0698" in vocabulary.tokens
    assert "*" in vocabulary.tokens
    assert "@" not in vocabulary.tokens
    assert "~" not in vocabulary.tokens
    assert vocabulary.corpus_line_count == 4
    assert vocabulary.unknown_line_count == 2
    assert vocabulary.dropped_rare_counts == {"@": 1, "~": 1}


def test_decode_emits_replacement_char_for_unk_and_skips_blank_pad():
    vocabulary = build_vocabulary(["\u06a9\u062a\u0627\u0628"], min_frequency=1)

    encoded_with_unknown = vocabulary.encode("\u06a9@\u0628")
    assert encoded_with_unknown[1] == vocabulary.unk_id

    ids_with_ctc_blanks = [
        vocabulary.blank_id,
        encoded_with_unknown[0],
        vocabulary.blank_id,
        vocabulary.unk_id,
        vocabulary.pad_id,
        encoded_with_unknown[2],
    ]
    assert vocabulary.decode(ids_with_ctc_blanks) == f"\u06a9{UNK_DECODE_SYMBOL}\u0628"


def test_save_and_load_preserve_ids_and_provenance(tmp_path: Path):
    corpus_lines = ["\u06a9\u062a\u0627\u0628 *", "\u06c1\u06d2 @"]
    original_vocab = build_vocabulary(corpus_lines, min_frequency=2)
    vocab_file_path = tmp_path / "vocab.json"

    original_vocab.save(vocab_file_path)
    loaded_vocab = CharacterVocabulary.load(vocab_file_path)

    assert loaded_vocab.tokens == original_vocab.tokens
    assert loaded_vocab.version == original_vocab.version == 1
    assert loaded_vocab.fold_table_version == load_fold_table().version
    assert loaded_vocab.min_frequency == 2
    assert loaded_vocab.corpus_line_count == 2
    assert loaded_vocab.unknown_line_count == 2
    assert loaded_vocab.dropped_rare_counts == {"*": 1, "@": 1}

    raw_payload = json.loads(vocab_file_path.read_text(encoding="utf-8"))
    assert raw_payload["tokens"][:5] == list(SPECIAL_TOKENS)


def test_extend_preserves_v1_ids_and_appends_new_symbols_in_order():
    v1_vocab = build_vocabulary(["\u06a9\u062a\u0627\u0628"], min_frequency=1)
    v1_size = v1_vocab.size

    # Introduce Arabic-only characters (for example v2 handwriting extensions) & existing ones.
    v2_vocab = v1_vocab.extend(["\u06a9\u062a\u0627\u0628 \u062b\u0630 #!"])

    assert v2_vocab.version == v1_vocab.version + 1
    assert v2_vocab.tokens[:v1_size] == v1_vocab.tokens
    assert v2_vocab.tokens[v1_size:] == ("!", "#")
    assert (
        v2_vocab.encode("\u06a9\u062a\u0627\u0628")
        == v1_vocab.encode("\u06a9\u062a\u0627\u0628")
    )


def test_audit_vocabulary_coverage_reports_unseen_symbols():
    vocabulary = build_vocabulary(["\u06a9\u062a\u0627\u0628 \u06c1\u06d2"], min_frequency=1)
    total_lines, lines_with_unk, unseen_counts = audit_vocabulary_coverage(
        vocabulary,
        ["\u06a9\u062a\u0627\u0628", "\u06a9\u062a\u0627\u0628 _*", "\u06c1\u06d2 _"],
    )

    assert total_lines == 3
    assert lines_with_unk == 2
    assert unseen_counts == {"U+005F (_)": 2, "U+002A (*)": 1}


def test_vocabulary_validation_errors():
    with pytest.raises(ValueError, match="empty corpus"):
        build_vocabulary([])

    with pytest.raises(ValueError, match="must start with"):
        CharacterVocabulary(["wrong", "<pad>", "<bos>", "<eos>", "<unk>"])

    with pytest.raises(ValueError, match="duplicate tokens"):
        CharacterVocabulary([*SPECIAL_TOKENS, "a", "a"])

    vocabulary = build_vocabulary(["\u06a9"], min_frequency=1)
    with pytest.raises(ValueError, match="out of range"):
        vocabulary.decode([vocabulary.size])

    with pytest.raises(TypeError, match="must be a str"):
        vocabulary.encode(123)  # type: ignore[arg-type]
