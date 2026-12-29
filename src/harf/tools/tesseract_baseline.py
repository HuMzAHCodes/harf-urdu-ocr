# CONCEPT: setup
"""Evaluate Tesseract Urdu OCR (``urd``) on phase-run manifests for baseline CER (TC-15).

Concept: setup (baseline). Requirements: NFR-01. Tests: TC-15.
Decisions: D-17, D-32, D-57 to D-60.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from harf.data.manifest import ManifestEntry, read_manifest
from harf.data.shards import load_shard_image, parse_shard_image_path
from harf.evaluation.metrics import ErrorRateReport, compute_error_rates

DEFAULT_TESSERACT_LANG = "urd"
DEFAULT_TESSERACT_PSM = 7


def assert_tesseract_available(lang: str = DEFAULT_TESSERACT_LANG) -> str:
    """Verify the ``tesseract`` binary and requested language pack are installed.

    Returns:
        Tesseract version line reported by ``tesseract --version``.

    Raises:
        RuntimeError: If ``tesseract`` is missing or lacks ``lang``.
    """
    binary = shutil.which("tesseract")
    if binary is None:
        raise RuntimeError(
            "tesseract binary not found on PATH. Install on Colab/Ubuntu via: "
            "apt-get update && apt-get install -y tesseract-ocr tesseract-ocr-urd"
        )

    version_result = subprocess.run(
        [binary, "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    langs_result = subprocess.run(
        [binary, "--list-langs"],
        capture_output=True,
        text=True,
        check=True,
    )
    installed_langs = {line.strip() for line in langs_result.stdout.splitlines() if line.strip()}
    if lang not in installed_langs:
        raise RuntimeError(
            f"Tesseract language pack '{lang}' not installed (found: {sorted(installed_langs)}). "
            "Install on Colab/Ubuntu via: apt-get install -y tesseract-ocr-urd"
        )
    first_line = (version_result.stdout or version_result.stderr).splitlines()[0]
    return first_line.strip()


def _run_tesseract_on_file(
    image_file: Path,
    *,
    lang: str,
    psm: int,
) -> str:
    """Invoke Tesseract CLI on a single line image and return raw stdout text."""
    env = dict(os.environ)
    env["OMP_THREAD_LIMIT"] = "1"
    result = subprocess.run(
        ["tesseract", str(image_file), "stdout", "-l", lang, "--psm", str(psm)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Tesseract failed on {image_file} (code {result.returncode}): {result.stderr.strip()}"
        )
    return result.stdout.strip()


def recognise_manifest_entry(
    entry: ManifestEntry,
    *,
    data_root: Path,
    lang: str = DEFAULT_TESSERACT_LANG,
    psm: int = DEFAULT_TESSERACT_PSM,
) -> str:
    """Run Tesseract line recognition on one manifest entry (disk file or ``.tar`` shard)."""
    shard_parts = parse_shard_image_path(entry.image_path)
    if shard_parts is None:
        image_file = data_root / entry.image_path
        if not image_file.exists():
            raise FileNotFoundError(f"Line image not found: {image_file}")
        return _run_tesseract_on_file(image_file, lang=lang, psm=psm)

    shard_rel_path, member_name = shard_parts
    image = load_shard_image(data_root / shard_rel_path, member_name)
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
        temp_path = Path(temp_file.name)
    try:
        image.save(temp_path)
        return _run_tesseract_on_file(temp_path, lang=lang, psm=psm)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def evaluate_tesseract_on_manifest(
    manifest_path: Path,
    *,
    data_root: Path,
    lang: str = DEFAULT_TESSERACT_LANG,
    psm: int = DEFAULT_TESSERACT_PSM,
    max_lines: int | None = None,
    workers: int = 2,
) -> tuple[ErrorRateReport, list[tuple[str, str]]]:
    """Evaluate Tesseract across ``manifest_path`` using canonical metrics (TC-15, NFR-01).

    Args:
        manifest_path: JSONL manifest path (e.g. ``upti_test.jsonl``).
        data_root: Root directory containing image paths referenced by the manifest.
        lang: Tesseract language code (``'urd'`` by default).
        psm: Page segmentation mode (``7`` treats each image as one text line).
        max_lines: Optional prefix cap for fast sanity runs.
        workers: Thread worker count running ``OMP_THREAD_LIMIT=1`` subprocesses.

    Returns:
        Tuple ``(ErrorRateReport, sample_pairs)`` with up to 5 ``(ref, pred)`` samples.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if max_lines is not None and max_lines < 1:
        raise ValueError(f"max_lines must be >= 1, got {max_lines}")

    assert_tesseract_available(lang=lang)
    entries = read_manifest(manifest_path)
    if max_lines is not None:
        entries = entries[:max_lines]

    references = [entry.text for entry in entries]
    if workers == 1:
        predictions = [
            recognise_manifest_entry(entry, data_root=data_root, lang=lang, psm=psm)
            for entry in entries
        ]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            predictions = list(
                executor.map(
                    lambda entry: recognise_manifest_entry(
                        entry,
                        data_root=data_root,
                        lang=lang,
                        psm=psm,
                    ),
                    entries,
                )
            )

    report = compute_error_rates(references, predictions)
    sample_pairs = list(zip(references[:5], predictions[:5], strict=True))
    return report, sample_pairs


def build_argument_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ``python -m harf.tools.tesseract_baseline``."""
    parser = argparse.ArgumentParser(
        description="Run Tesseract Urdu baseline on phase-run JSONL manifests (TC-15)."
    )
    parser.add_argument(
        "--manifests",
        nargs="+",
        type=Path,
        required=True,
        help="One or more evaluation JSONL manifest paths.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root directory holding raw dataset folders or .tar shards.",
    )
    parser.add_argument("--lang", type=str, default=DEFAULT_TESSERACT_LANG)
    parser.add_argument("--psm", type=int, default=DEFAULT_TESSERACT_PSM)
    parser.add_argument("--max-lines", type=int, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point reporting Tesseract CER/no-aerab CER/WER across manifests."""
    args = build_argument_parser().parse_args(argv)
    version_line = assert_tesseract_available(lang=args.lang)
    print(f"Tesseract: {version_line} | lang={args.lang} | psm={args.psm}")

    summary: dict[str, object] = {
        "tesseract_version": version_line,
        "lang": args.lang,
        "psm": args.psm,
        "splits": {},
    }
    splits_summary: dict[str, object] = {}

    for manifest_path in args.manifests:
        split_name = manifest_path.stem
        report, sample_pairs = evaluate_tesseract_on_manifest(
            manifest_path,
            data_root=args.data_root,
            lang=args.lang,
            psm=args.psm,
            max_lines=args.max_lines,
            workers=args.workers,
        )
        print(
            f"[{split_name}] lines={report.total_lines} "
            f"cer={report.cer:.4f} "
            f"no_aerab_cer={report.no_aerab_cer:.4f} "
            f"wer={report.wer:.4f} "
            f"line_acc={report.line_accuracy:.4f}"
        )
        splits_summary[split_name] = {
            "report": asdict(report),
            "sample_pairs": [
                {"reference": ref, "prediction": pred} for ref, pred in sample_pairs
            ],
        }

    summary["splits"] = splits_summary
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
