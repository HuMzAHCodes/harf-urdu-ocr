# CONCEPT: training-loop
"""Phase 1 checkpoint evaluation entry point over fixed benchmark manifests.

Concept: training-loop. Requirements: FR-08, FR-14. Tests: TC-17.
Decisions: D-17, D-32, D-67 to D-70.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from harf.config import ExperimentConfig, load_experiment_config, resolve_device
from harf.data.manifest import read_manifest
from harf.data.vocabulary import CharacterVocabulary
from harf.train import (
    build_line_dataloader,
    build_p1_model,
    load_combined_manifests,
    load_or_build_vocabulary,
)
from harf.training.checkpoints import load_checkpoint
from harf.training.loop import EvaluationResult, evaluate_model
from harf.training.losses import CtcLossWrapper


def _resolve_eval_vocabulary(
    config: ExperimentConfig,
    checkpoint_path: Path,
) -> CharacterVocabulary:
    """Resolve exact training vocabulary from disk JSON, checkpoint metadata, or train splits."""
    vocab_path = config.data.vocab_path
    if vocab_path is not None and vocab_path.exists():
        return CharacterVocabulary.load(vocab_path)

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    vocab_meta = payload.get("vocab_metadata")
    if isinstance(vocab_meta, dict) and isinstance(vocab_meta.get("tokens"), list):
        return CharacterVocabulary(
            tokens=vocab_meta["tokens"],
            version=int(vocab_meta.get("version", 1)),
        )

    train_entries = load_combined_manifests(config.data.train_manifests)
    return load_or_build_vocabulary(config, train_entries)


def evaluate_checkpoint(
    config: ExperimentConfig,
    *,
    checkpoint_path: Path,
    splits: Sequence[str] | None = None,
    output_json_path: Path | None = None,
) -> dict[str, EvaluationResult]:
    """Evaluate a saved checkpoint across one or more configured eval splits (FR-14, TC-17).

    Args:
        config: Validated ``ExperimentConfig``.
        checkpoint_path: Path to ``best.pt`` or ``last.pt``.
        splits: Optional subset of split names in ``config.data.eval_manifests``;
            defaults to all configured evaluation splits.
        output_json_path: Optional destination JSON file storing summary metrics.

    Returns:
        Mapping from split name to ``EvaluationResult``.

    Raises:
        ValueError: If any requested split name is missing from ``config.data.eval_manifests``.
    """
    selected_splits = (
        list(splits) if splits is not None else list(config.data.eval_manifests.keys())
    )
    unknown_splits = [name for name in selected_splits if name not in config.data.eval_manifests]
    if unknown_splits:
        raise ValueError(
            f"Unknown evaluation split(s) {unknown_splits}; "
            f"configured splits: {sorted(config.data.eval_manifests)}"
        )

    device = resolve_device(config.training.device)
    vocabulary = _resolve_eval_vocabulary(config, checkpoint_path)
    model = build_p1_model(config, vocab_size=vocabulary.size, device=device)
    metadata = load_checkpoint(
        checkpoint_path,
        model=model,
        restore_rng=False,
        map_location=device,
    )

    criterion = CtcLossWrapper()
    pin_memory = device.type == "cuda"
    results: dict[str, EvaluationResult] = {}

    for split_name in selected_splits:
        entries = read_manifest(config.data.eval_manifests[split_name])
        eval_loader = build_line_dataloader(
            entries,
            config=config,
            vocabulary=vocabulary,
            shuffle=False,
            seed=config.seed,
            pin_memory=pin_memory,
        )
        results[split_name] = evaluate_model(
            model=model,
            data_loader=eval_loader,
            vocabulary=vocabulary,
            criterion=criterion,
            device=device,
            use_amp=config.training.use_amp,
        )

    if output_json_path is not None:
        serialisable = {
            "run_name": config.run_name,
            "checkpoint": str(checkpoint_path),
            "epoch": metadata.epoch,
            "global_step": metadata.global_step,
            "splits": {
                split_name: {
                    "loss": result.loss,
                    "report": asdict(result.report),
                    "sample_pairs": [
                        {"reference": ref, "prediction": pred}
                        for ref, pred in result.sample_pairs
                    ],
                }
                for split_name, result in results.items()
            },
        }
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        output_json_path.write_text(
            json.dumps(serialisable, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return results


def build_argument_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ``python -m harf.evaluate``."""
    parser = argparse.ArgumentParser(description="Evaluate a Harf Phase 1 OCR checkpoint.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/p1_cnn_ctc.yaml"),
        help="Path to experiment YAML configuration file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint (.pt) path; defaults to <checkpoint_dir>/best.pt.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="Optional split names to evaluate (defaults to all config eval_manifests).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path; defaults to <metrics_dir>/eval_summary.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for evaluating a saved checkpoint on fixed splits."""
    args = build_argument_parser().parse_args(argv)
    config = load_experiment_config(args.config)
    checkpoint_path = (
        args.checkpoint
        if args.checkpoint is not None
        else config.output.checkpoint_dir / "best.pt"
    )
    output_json_path = (
        args.output
        if args.output is not None
        else config.output.metrics_dir / "eval_summary.json"
    )

    results = evaluate_checkpoint(
        config,
        checkpoint_path=checkpoint_path,
        splits=args.splits,
        output_json_path=output_json_path,
    )
    for split_name, result in results.items():
        report = result.report
        print(
            f"[{split_name}] lines={report.total_lines} "
            f"loss={result.loss:.4f} "
            f"cer={report.cer:.4f} "
            f"no_aerab_cer={report.no_aerab_cer:.4f} "
            f"wer={report.wer:.4f} "
            f"line_acc={report.line_accuracy:.4f}"
        )


if __name__ == "__main__":
    main()
