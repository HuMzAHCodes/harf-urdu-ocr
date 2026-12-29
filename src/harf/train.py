# CONCEPT: training-loop
"""Phase 1 training entry point driven by typed YAML configuration.

Concept: training-loop. Requirements: FR-08, FR-09, NFR-11. Tests: TC-17.
Decisions: D-53, D-55, D-61 to D-63, D-67 to D-70.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from harf.config import ExperimentConfig, dump_config_dict, load_experiment_config, resolve_device
from harf.data.bucketing import BucketBatchSampler
from harf.data.datasets import LineBatch, LineDataset, make_collate_fn
from harf.data.manifest import ManifestEntry, assert_no_text_leakage, read_manifest
from harf.data.preprocessing import PreprocessConfig
from harf.data.vocabulary import CharacterVocabulary, build_vocabulary
from harf.models.cnn_ctc import CnnCtcModel
from harf.models.cnn_encoder import CnnLineEncoder
from harf.training.loop import EpochMetrics, MetricLogger, fit
from harf.training.losses import CtcLossWrapper
from harf.training.seed import make_worker_init_fn, seed_everything


def load_combined_manifests(manifest_paths: Sequence[Path]) -> list[ManifestEntry]:
    """Read and concatenate one or more validated JSONL manifest files."""
    combined_entries: list[ManifestEntry] = []
    for manifest_path in manifest_paths:
        combined_entries.extend(read_manifest(manifest_path))
    return combined_entries


def load_or_build_vocabulary(
    config: ExperimentConfig,
    train_entries: Sequence[ManifestEntry],
) -> CharacterVocabulary:
    """Load frozen vocabulary JSON if present, else build from training labels and save."""
    vocab_path = config.data.vocab_path
    if vocab_path is not None and vocab_path.exists():
        return CharacterVocabulary.load(vocab_path)

    vocabulary = build_vocabulary(
        (entry.text for entry in train_entries),
        min_frequency=config.data.vocab_min_frequency,
    )
    if vocab_path is not None:
        vocabulary.save(vocab_path)
    return vocabulary


def build_line_dataloader(
    entries: Sequence[ManifestEntry],
    *,
    config: ExperimentConfig,
    vocabulary: CharacterVocabulary,
    shuffle: bool,
    seed: int,
    pin_memory: bool = False,
) -> DataLoader[LineBatch]:
    """Build a width-bucketed ``DataLoader`` returning collated ``LineBatch`` items."""
    preprocess_config = PreprocessConfig(
        target_height=config.data.target_height,
        max_width=config.data.max_width,
    )
    dataset = LineDataset(
        entries,
        data_root=config.data.data_root,
        vocabulary=vocabulary,
        preprocess_config=preprocess_config,
    )
    batch_sampler = BucketBatchSampler(
        dataset.widths,
        config.data.batch_size,
        bucket_boundaries=config.data.bucket_boundaries,
        shuffle=shuffle,
        seed=seed,
    )
    collate_fn = make_collate_fn(
        bucket_boundaries=config.data.bucket_boundaries,
        pad_id=vocabulary.pad_id,
    )
    worker_count = config.data.num_workers
    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=worker_count,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        worker_init_fn=make_worker_init_fn(seed) if worker_count > 0 else None,
    )


def build_p1_model(
    config: ExperimentConfig,
    *,
    vocab_size: int,
    device: torch.device,
) -> CnnCtcModel:
    """Instantiate ``CnnCtcModel`` from ``ExperimentConfig`` and move it to ``device``."""
    encoder = CnnLineEncoder(
        stage_channels=config.model.stage_channels,
        pool_kernels=config.model.pool_kernels,
    )
    return CnnCtcModel(vocab_size=vocab_size, encoder=encoder).to(device)


def run_training(
    config: ExperimentConfig,
    *,
    resume_from: Path | None = None,
    num_epochs_override: int | None = None,
) -> list[EpochMetrics]:
    """Execute end-to-end training from validated ``ExperimentConfig`` (FR-09, TC-17)."""
    seed_everything(config.seed, deterministic=config.deterministic)
    device = resolve_device(config.training.device)

    train_entries = load_combined_manifests(config.data.train_manifests)
    all_eval_entries = load_combined_manifests(list(config.data.eval_manifests.values()))
    assert_no_text_leakage(train_entries, all_eval_entries)

    primary_eval_entries = read_manifest(
        config.data.eval_manifests[config.data.primary_eval_split]
    )
    vocabulary = load_or_build_vocabulary(config, train_entries)

    pin_memory = device.type == "cuda"
    train_loader = build_line_dataloader(
        train_entries,
        config=config,
        vocabulary=vocabulary,
        shuffle=True,
        seed=config.seed,
        pin_memory=pin_memory,
    )
    eval_loader = build_line_dataloader(
        primary_eval_entries,
        config=config,
        vocabulary=vocabulary,
        shuffle=False,
        seed=config.seed,
        pin_memory=pin_memory,
    )

    model = build_p1_model(config, vocab_size=vocabulary.size, device=device)
    criterion = CtcLossWrapper()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    logger = MetricLogger(
        metrics_jsonl_path=config.output.metrics_dir / "metrics.jsonl",
        tensorboard_dir=config.output.tensorboard_dir,
    )
    num_epochs = (
        num_epochs_override if num_epochs_override is not None else config.training.num_epochs
    )
    try:
        history = fit(
            model=model,
            train_loader=train_loader,
            eval_loader=eval_loader,
            vocabulary=vocabulary,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            num_epochs=num_epochs,
            checkpoint_dir=config.output.checkpoint_dir,
            resume_from=resume_from,
            use_amp=config.training.use_amp,
            max_grad_norm=config.training.max_grad_norm,
            logger=logger,
            config_snapshot=dump_config_dict(config),
        )
    finally:
        logger.close()

    return history


def build_argument_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ``python -m harf.train``."""
    parser = argparse.ArgumentParser(description="Train Phase 1 CNN+CTC Urdu OCR model.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/p1_cnn_ctc.yaml"),
        help="Path to experiment YAML configuration file.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint (.pt) path to resume training from.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch count override.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for training Harf."""
    args = build_argument_parser().parse_args(argv)
    config = load_experiment_config(args.config)
    history = run_training(
        config,
        resume_from=args.resume,
        num_epochs_override=args.epochs,
    )
    for epoch_metrics in history:
        print(
            f"epoch={epoch_metrics.epoch:02d} "
            f"train_loss={epoch_metrics.train_loss:.4f} "
            f"val_loss={epoch_metrics.val_loss:.4f} "
            f"cer={epoch_metrics.cer:.4f} "
            f"no_aerab_cer={epoch_metrics.no_aerab_cer:.4f} "
            f"wer={epoch_metrics.wer:.4f} "
            f"time={epoch_metrics.duration_seconds:.1f}s"
        )


if __name__ == "__main__":
    main()
