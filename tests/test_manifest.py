"""Tests for JSONL manifests, dataset loaders, leakage checks, and .tar shards.

Concept: line-dataset-and-bucketing. Requirements: FR-05, NFR-11.
Tests: TC-14, TC-23.
"""

import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from harf.data.corpus import CorpusLine, compute_text_hash
from harf.data.loaders.upti import load_upti_manifests
from harf.data.loaders.utrset import load_utrset_manifests
from harf.data.manifest import (
    ManifestEntry,
    assert_no_text_leakage,
    build_manifest_entry,
    compute_manifest_sha256,
    filter_leaked_entries,
    read_manifest,
    write_manifest,
)
from harf.data.shards import (
    load_shard_image,
    parse_shard_image_path,
    write_synthetic_shards,
)


def _create_dummy_png(image_path: Path, width: int = 100, height: int = 32) -> None:
    image_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("L", (width, height), color=240).save(image_path)


def test_manifest_round_trip_and_required_fields(tmp_path: Path):
    """TC-14: manifest JSONL stores and validates all required fields and SHA-256."""
    entries = [
        build_manifest_entry(
            line_id="syn_001",
            image_path="shards/train_00000.tar#syn_001.png",
            raw_text="\u0643\u062a\u0627\u0628 \u06c1\u06d2 ",
            source="synthetic",
            split="train",
            font="NotoNastaliqUrdu",
            font_size=36,
            domain="corpus",
            scaled_width=240,
        ),
        build_manifest_entry(
            line_id="upti_001",
            image_path="upti/UPTI/data_valid/test/0.png",
            raw_text="\u067e\u0627\u06a9\u0633\u062a\u0627\u0646",
            source="upti",
            split="test",
            domain="news",
            scaled_width=180,
        ),
    ]

    manifest_path = tmp_path / "manifests" / "sample.jsonl"
    written_sha = write_manifest(manifest_path, entries)
    loaded_entries = read_manifest(manifest_path)

    assert len(written_sha) == 64
    assert compute_manifest_sha256(manifest_path, short_length=12) == written_sha[:12]
    assert loaded_entries == entries
    assert loaded_entries[0].text == "\u06a9\u062a\u0627\u0628 \u06c1\u06d2"
    assert loaded_entries[0].text_hash == compute_text_hash(loaded_entries[0].text)


def test_manifest_validation_rejects_bad_rows(tmp_path: Path):
    """TC-14: invalid split, unnormalised text, or wrong text_hash raise ValueError."""
    valid_text = "\u06a9\u062a\u0627\u0628"
    bad_payloads = [
        # Unknown split name
        {
            "line_id": "bad_1",
            "image_path": "a.png",
            "text": valid_text,
            "source": "upti",
            "split": "invalid_split",
            "text_hash": compute_text_hash(valid_text),
        },
        # Unnormalised Arabic kaf in manifest text
        {
            "line_id": "bad_2",
            "image_path": "a.png",
            "text": "\u0643\u062a\u0627\u0628",
            "source": "upti",
            "split": "train",
            "text_hash": compute_text_hash("\u0643\u062a\u0627\u0628"),
        },
        # Mismatched text_hash
        {
            "line_id": "bad_3",
            "image_path": "a.png",
            "text": valid_text,
            "source": "upti",
            "split": "train",
            "text_hash": "0" * 64,
        },
    ]

    for index, payload in enumerate(bad_payloads):
        bad_path = tmp_path / f"bad_{index}.jsonl"
        bad_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid manifest entry"):
            read_manifest(bad_path)

    with pytest.raises(ValueError):
        ManifestEntry.model_validate({**bad_payloads[0], "split": "train", "extra_key": 1})


def test_assert_no_text_leakage_catches_shared_hash():
    """TC-23 / NFR-11: shared text_hash across train and eval raises ValueError."""
    train_entry = build_manifest_entry(
        line_id="tr_1",
        image_path="a.png",
        raw_text="\u06a9\u062a\u0627\u0628 \u06c1\u06d2",
        source="synthetic",
        split="train",
    )
    disjoint_test = build_manifest_entry(
        line_id="te_1",
        image_path="b.png",
        raw_text="\u067e\u0627\u06a9\u0633\u062a\u0627\u0646",
        source="upti",
        split="test",
    )
    assert_no_text_leakage([train_entry], [disjoint_test])

    leaked_test = build_manifest_entry(
        line_id="te_2",
        image_path="c.png",
        raw_text="\u0643\u062a\u0627\u0628 \u0640 \u06c1\u06d2",
        source="upti",
        split="test",
    )
    with pytest.raises(ValueError, match="Text leakage detected"):
        assert_no_text_leakage([train_entry], [disjoint_test, leaked_test])


def test_filter_leaked_entries_drops_train_overlaps_and_keeps_eval():
    """D-56 / TC-23: filter_leaked_entries removes overlapping train rows cleanly."""
    clean_train = build_manifest_entry(
        line_id="tr_clean",
        image_path="tr_0.png",
        raw_text="\u0627\u064f\u0631\u062f\u064f\u0648 \u0627\u062f\u0628",
        source="upti",
        split="train",
    )
    leaked_train = build_manifest_entry(
        line_id="tr_leaked",
        image_path="tr_1.png",
        raw_text="\u0643\u062a\u0627\u0628 \u0640 \u06c1\u06d2",
        source="upti",
        split="train",
    )
    eval_entry = build_manifest_entry(
        line_id="te_keep",
        image_path="te_0.png",
        raw_text="\u06a9\u062a\u0627\u0628 \u06c1\u06d2",
        source="upti",
        split="test",
    )

    filtered_train, dropped_count = filter_leaked_entries(
        [clean_train, leaked_train],
        [eval_entry],
    )
    assert dropped_count == 1
    assert filtered_train == [clean_train]
    assert_no_text_leakage(filtered_train, [eval_entry])


def test_load_upti_manifests_resolves_nested_tree_and_caches_widths(tmp_path: Path):
    """TC-14: UPTI loader creates train and test manifests with scaled_width."""
    upti_root = tmp_path / "raw" / "upti" / "UPTI"
    _create_dummy_png(upti_root / "data" / "test" / "0.png", width=150, height=32)
    _create_dummy_png(upti_root / "data_valid" / "test" / "1.png", width=80, height=32)

    (upti_root / "data" / "gt.txt").write_text(
        "test/0.png\t\u06a9\u062a\u0627\u0628 \n",
        encoding="utf-8",
    )
    (upti_root / "data_valid" / "gt.txt").write_text(
        "test/1.png\t\u06c1\u06d2\n",
        encoding="utf-8",
    )

    manifests = load_upti_manifests(tmp_path / "raw" / "upti", relative_root=tmp_path / "raw")
    assert len(manifests["train"]) == 1
    assert len(manifests["test"]) == 1
    assert manifests["train"][0].image_path == "upti/UPTI/data/test/0.png"
    assert manifests["train"][0].scaled_width == 300
    assert manifests["test"][0].scaled_width == 160


def test_load_utrset_manifests_handles_space_separated_rows(tmp_path: Path):
    """TC-14: UTRSet-Real loader handles both tab and space-separated gt.txt rows."""
    utr_root = tmp_path / "utrset_real" / "UTRSet-Real"
    _create_dummy_png(utr_root / "train" / "test" / "0.jpg", width=100, height=32)
    _create_dummy_png(utr_root / "train" / "test" / "1.jpg", width=120, height=32)
    _create_dummy_png(utr_root / "test" / "test" / "2.jpg", width=90, height=32)

    (utr_root / "train" / "gt.txt").write_text(
        "test/0.jpg\t\u06a9\u062a\u0627\u0628\n"
        "test/1.jpg  \u067e\u0627\u06a9\u0633\u062a\u0627\u0646\n",
        encoding="utf-8",
    )
    (utr_root / "test" / "gt.txt").write_text(
        "test/2.jpg\t\u0634\u0627\u06c1\u0627\u0646\u06c1\n",
        encoding="utf-8",
    )

    manifests = load_utrset_manifests(tmp_path / "utrset_real")
    assert len(manifests["train"]) == 2
    assert manifests["train"][1].text == "\u067e\u0627\u06a9\u0633\u062a\u0627\u0646"
    assert len(manifests["test"]) == 1
    assert manifests["test"][0].source == "utrset_real"


def test_write_and_load_synthetic_tar_shards(tmp_path: Path):
    """D-46 / D-54: write_synthetic_shards writes .tar archives readable without unpacking."""
    lines = [
        CorpusLine(
            text="\u06a9\u062a\u0627\u0628 \u06c1\u06d2",
            text_hash=compute_text_hash("\u06a9\u062a\u0627\u0628 \u06c1\u06d2"),
            split="train",
        ),
        CorpusLine(
            text="\u067e\u0627\u06a9\u0633\u062a\u0627\u0646",
            text_hash=compute_text_hash("\u067e\u0627\u06a9\u0633\u062a\u0627\u0646"),
            split="train",
        ),
        CorpusLine(
            text="\u0627\u064f\u0631\u062f\u064f\u0648",
            text_hash=compute_text_hash("\u0627\u064f\u0631\u062f\u064f\u0648"),
            split="train",
        ),
    ]
    fake_font_path = tmp_path / "fonts" / "TestFont.ttf"
    fake_font_path.parent.mkdir(parents=True, exist_ok=True)
    fake_font_path.write_bytes(b"dummy")

    def fake_render(text: str, font_path: Path, seed: int = 0, config=None) -> Image.Image:
        del font_path, config
        return Image.new("L", (80 + len(text) * 5, 32), color=200 + (seed % 20))

    entries = write_synthetic_shards(
        lines,
        [fake_font_path],
        tmp_path / "shards",
        relative_root=tmp_path,
        lines_per_shard=2,
        seed=5,
        render_fn=fake_render,
    )

    assert len(entries) == 3
    assert (tmp_path / "shards" / "synthetic_00000.tar").exists()
    assert (tmp_path / "shards" / "synthetic_00001.tar").exists()

    parsed_ref = parse_shard_image_path(entries[2].image_path)
    assert parsed_ref is not None
    tar_rel_path, member_name = parsed_ref
    assert tar_rel_path == "shards/synthetic_00001.tar"

    tar_cache: dict[Path, tarfile.TarFile] = {}
    loaded_image = load_shard_image(
        tmp_path / tar_rel_path,
        member_name,
        tar_cache=tar_cache,
    )
    assert loaded_image.mode == "L"
    assert np.asarray(loaded_image).shape[0] == 32
    for handle in tar_cache.values():
        handle.close()
