# CONCEPT: training-loop
"""Mixed-precision training, evaluation, one-batch overfit, and logging loops.

Concept: training-loop. Requirements: FR-08, FR-09. Tests: TC-11, TC-12, TC-17.
Decisions: D-32, D-67 to D-70.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from harf.data.datasets import LineBatch
from harf.data.vocabulary import CharacterVocabulary
from harf.evaluation.metrics import ErrorRateReport, compute_error_rates
from harf.models.cnn_ctc import CnnCtcModel
from harf.models.decoding import greedy_ctc_decode
from harf.training.checkpoints import load_checkpoint, save_run_checkpoints
from harf.training.losses import CtcLossWrapper


@dataclass(frozen=True)
class EvaluationResult:
    """Loss, standard + no-aerab error metrics, and sample predictions on an eval split.

    Attributes:
        loss: Sample-weighted mean CTC loss over the split.
        report: Corpus ``ErrorRateReport`` containing ``cer``, ``no_aerab_cer``,
            ``wer``, and ``line_accuracy``.
        sample_pairs: Up to ``max_samples`` ``(reference, prediction)`` pairs for inspection.
    """

    loss: float
    report: ErrorRateReport
    sample_pairs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class EpochMetrics:
    """Per-epoch training and validation record persisted to JSONL and TensorBoard.

    Attributes:
        epoch: Zero-based epoch index.
        global_step: Cumulative optimiser steps completed after this epoch.
        train_loss: Mean training CTC loss across epoch samples.
        val_loss: Mean validation CTC loss across evaluation samples.
        cer: Validation Character Error Rate.
        no_aerab_cer: Validation CER with optional diacritics stripped (D-32).
        wer: Validation Word Error Rate.
        line_accuracy: Exact line match accuracy on validation split.
        learning_rate: Active optimiser learning rate at epoch end.
        duration_seconds: Wall-clock duration of training plus validation for this epoch.
    """

    epoch: int
    global_step: int
    train_loss: float
    val_loss: float
    cer: float
    no_aerab_cer: float
    wer: float
    line_accuracy: float
    learning_rate: float
    duration_seconds: float


@dataclass(frozen=True)
class OverfitResult:
    """Outcome of overfitting a single batch to verify forward/backward plumbing (TC-11).

    Attributes:
        loss_history: Training CTC loss recorded at each optimisation step.
        initial_loss: Step-0 CTC loss.
        final_loss: Final-step CTC loss.
        eval_cer: Greedy ``model.eval()`` CER computed on the same batch after training.
        eval_report: Full ``ErrorRateReport`` on the overfitted batch.
        predictions: Greedy-decoded predictions in batch order.
    """

    loss_history: tuple[float, ...]
    initial_loss: float
    final_loss: float
    eval_cer: float
    eval_report: ErrorRateReport
    predictions: tuple[str, ...]


class MetricLogger:
    """JSONL + optional TensorBoard logger for Phase 1+ runs (D-67, OI-02).

    Always writes line-delimited JSON to ``metrics_jsonl_path`` so offline runs and
    unit tests work with zero extra dependencies, and mirrors scalars to Drive
    TensorBoard logs when ``tensorboard`` is available.
    """

    def __init__(
        self,
        *,
        metrics_jsonl_path: Path | None = None,
        tensorboard_dir: Path | None = None,
    ) -> None:
        """Initialise optional JSONL and TensorBoard sinks."""
        self.metrics_jsonl_path = metrics_jsonl_path
        self.tensorboard_dir = tensorboard_dir
        self._tb_writer: Any = None

        if self.metrics_jsonl_path is not None:
            self.metrics_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        if self.tensorboard_dir is not None:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tensorboard_dir.mkdir(parents=True, exist_ok=True)
                self._tb_writer = SummaryWriter(log_dir=str(self.tensorboard_dir))
            except Exception:
                self._tb_writer = None

    @property
    def has_tensorboard(self) -> bool:
        """Return ``True`` when a TensorBoard ``SummaryWriter`` is active."""
        return self._tb_writer is not None

    def log_epoch(self, metrics: EpochMetrics) -> None:
        """Append ``metrics`` to JSONL and write scalars to TensorBoard if enabled."""
        if self.metrics_jsonl_path is not None:
            with self.metrics_jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(asdict(metrics), ensure_ascii=False) + "\n")

        if self._tb_writer is not None:
            epoch_step = metrics.epoch
            self._tb_writer.add_scalar("loss/train", metrics.train_loss, epoch_step)
            self._tb_writer.add_scalar("loss/val", metrics.val_loss, epoch_step)
            self._tb_writer.add_scalar("metrics/cer", metrics.cer, epoch_step)
            self._tb_writer.add_scalar("metrics/no_aerab_cer", metrics.no_aerab_cer, epoch_step)
            self._tb_writer.add_scalar("metrics/wer", metrics.wer, epoch_step)
            self._tb_writer.add_scalar("metrics/line_accuracy", metrics.line_accuracy, epoch_step)
            self._tb_writer.add_scalar("train/lr", metrics.learning_rate, epoch_step)
            self._tb_writer.flush()

    def close(self) -> None:
        """Flush and close the TensorBoard writer if open."""
        if self._tb_writer is not None:
            self._tb_writer.close()
            self._tb_writer = None


def create_grad_scaler(
    device: torch.device,
    *,
    use_amp: bool = True,
) -> torch.amp.GradScaler | None:
    """Create an enabled CUDA ``GradScaler`` on GPU or ``None`` on CPU (D-69)."""
    if device.type == "cuda" and use_amp:
        return torch.amp.GradScaler("cuda", enabled=True)
    return None


def train_one_step(
    *,
    model: CnnCtcModel,
    batch: LineBatch,
    criterion: CtcLossWrapper,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = True,
    max_grad_norm: float = 5.0,
) -> tuple[float, float]:
    """Run one forward/backward/clip/optimiser step on ``batch`` (FR-09, D-69).

    Args:
        model: Sequence model exposing ``compute_output_lengths``.
        batch: Collated ``LineBatch`` containing images and CTC targets.
        criterion: CTC loss module.
        optimizer: PyTorch optimiser (e.g. ``Adam``).
        device: Target compute device (``cpu`` or ``cuda``).
        scaler: Optional ``GradScaler`` returned by ``create_grad_scaler``.
        use_amp: Enable ``float16`` autocast when running on CUDA.
        max_grad_norm: Upper L2 norm bound applied after ``scaler.unscale_``.

    Returns:
        Tuple ``(scalar_loss, pre_clip_grad_norm)``.

    Raises:
        ValueError: If ``max_grad_norm <= 0`` or loss becomes non-finite.
    """
    if max_grad_norm <= 0.0:
        raise ValueError(f"max_grad_norm must be > 0, got {max_grad_norm}")

    amp_enabled = device.type == "cuda" and use_amp
    non_blocking = device.type == "cuda"

    images = batch.images.to(device, non_blocking=non_blocking)  # (batch, 1, 64, width)
    targets_concat = batch.targets_concat.to(device, non_blocking=non_blocking)
    input_lengths = model.compute_output_lengths(batch.scaled_widths)

    optimizer.zero_grad(set_to_none=True)
    autocast_context = (
        torch.amp.autocast("cuda", dtype=torch.float16) if amp_enabled else nullcontext()
    )
    with autocast_context:
        logits = model(images)  # (batch, time_steps, vocab_size)
        loss = criterion(logits, targets_concat, input_lengths, batch.target_lengths)

    if not bool(torch.isfinite(loss.detach())):
        raise ValueError(f"Non-finite CTC training loss encountered: {float(loss.detach())}")

    if scaler is not None:
        scaler.scale(loss).backward()
        # Unscale before clipping so max_grad_norm acts on true parameter gradient magnitudes.
        scaler.unscale_(optimizer)
        grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).detach())
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).detach())
        optimizer.step()

    return float(loss.detach()), grad_norm


def train_one_epoch(
    *,
    model: CnnCtcModel,
    data_loader: Iterable[LineBatch],
    criterion: CtcLossWrapper,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = True,
    max_grad_norm: float = 5.0,
    global_step: int = 0,
) -> tuple[float, int]:
    """Run one full pass over ``data_loader`` in training mode (FR-09).

    Returns:
        Tuple ``(sample_weighted_mean_loss, updated_global_step)``.

    Raises:
        ValueError: If ``data_loader`` yields zero batches.
    """
    model.train()
    weighted_loss_sum = 0.0
    total_samples = 0
    current_step = global_step

    for batch in data_loader:
        step_loss, _grad_norm = train_one_step(
            model=model,
            batch=batch,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            max_grad_norm=max_grad_norm,
        )
        batch_size = int(batch.images.shape[0])
        weighted_loss_sum += step_loss * batch_size
        total_samples += batch_size
        current_step += 1

    if total_samples == 0:
        raise ValueError("train_one_epoch received an empty data_loader")

    return weighted_loss_sum / total_samples, current_step


@torch.no_grad()
def evaluate_model(
    *,
    model: CnnCtcModel,
    data_loader: Iterable[LineBatch],
    vocabulary: CharacterVocabulary,
    criterion: CtcLossWrapper,
    device: torch.device,
    use_amp: bool = True,
    max_samples: int = 5,
) -> EvaluationResult:
    """Evaluate ``model`` on ``data_loader`` and compute standard + no-aerab CER (FR-14).

    Raises:
        ValueError: If ``data_loader`` yields zero batches.
    """
    model.eval()
    amp_enabled = device.type == "cuda" and use_amp
    non_blocking = device.type == "cuda"

    weighted_loss_sum = 0.0
    total_samples = 0
    all_references: list[str] = []
    all_predictions: list[str] = []

    for batch in data_loader:
        images = batch.images.to(device, non_blocking=non_blocking)  # (batch, 1, 64, width)
        targets_concat = batch.targets_concat.to(device, non_blocking=non_blocking)
        input_lengths = model.compute_output_lengths(batch.scaled_widths)

        autocast_context = (
            torch.amp.autocast("cuda", dtype=torch.float16) if amp_enabled else nullcontext()
        )
        with autocast_context:
            logits = model(images)  # (batch, time_steps, vocab_size)
            loss = criterion(logits, targets_concat, input_lengths, batch.target_lengths)

        predictions = greedy_ctc_decode(logits, vocabulary, input_lengths=input_lengths)
        batch_size = int(batch.images.shape[0])
        weighted_loss_sum += float(loss.detach()) * batch_size
        total_samples += batch_size
        all_references.extend(batch.texts)
        all_predictions.extend(predictions)

    if total_samples == 0:
        raise ValueError("evaluate_model received an empty data_loader")

    report = compute_error_rates(all_references, all_predictions)
    sample_pairs = tuple(
        zip(all_references[:max_samples], all_predictions[:max_samples], strict=True)
    )
    return EvaluationResult(
        loss=weighted_loss_sum / total_samples,
        report=report,
        sample_pairs=sample_pairs,
    )


def overfit_one_batch(
    *,
    model: CnnCtcModel,
    batch: LineBatch,
    vocabulary: CharacterVocabulary,
    criterion: CtcLossWrapper,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_steps: int = 120,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = True,
    max_grad_norm: float = 5.0,
) -> OverfitResult:
    """Optimise repeatedly on a single fixed ``batch`` until eval CER drops (TC-11).

    Raises:
        ValueError: If ``num_steps < 1``.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")

    model.train()
    loss_history: list[float] = []
    for _step_index in range(num_steps):
        step_loss, _grad_norm = train_one_step(
            model=model,
            batch=batch,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            max_grad_norm=max_grad_norm,
        )
        loss_history.append(step_loss)

    eval_result = evaluate_model(
        model=model,
        data_loader=(batch,),
        vocabulary=vocabulary,
        criterion=criterion,
        device=device,
        use_amp=use_amp,
        max_samples=len(batch.texts),
    )
    predictions = tuple(pair[1] for pair in eval_result.sample_pairs)
    return OverfitResult(
        loss_history=tuple(loss_history),
        initial_loss=loss_history[0],
        final_loss=loss_history[-1],
        eval_cer=eval_result.report.cer,
        eval_report=eval_result.report,
        predictions=predictions,
    )


def fit(
    *,
    model: CnnCtcModel,
    train_loader: Iterable[LineBatch],
    eval_loader: Iterable[LineBatch],
    vocabulary: CharacterVocabulary,
    criterion: CtcLossWrapper,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    checkpoint_dir: Path | None = None,
    resume_from: Path | None = None,
    use_amp: bool = True,
    max_grad_norm: float = 5.0,
    logger: MetricLogger | None = None,
    config_snapshot: Mapping[str, Any] | None = None,
) -> list[EpochMetrics]:
    """Run multi-epoch training, evaluation, logging, and atomic checkpoints (FR-09, TC-12).

    Returns:
        List of ``EpochMetrics`` recorded for each newly completed epoch.

    Raises:
        ValueError: If ``num_epochs < 1``.
    """
    if num_epochs < 1:
        raise ValueError(f"num_epochs must be >= 1, got {num_epochs}")

    scaler = create_grad_scaler(device, use_amp=use_amp)
    start_epoch = 0
    global_step = 0
    best_val_cer: float | None = None

    if resume_from is not None:
        metadata = load_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            restore_rng=True,
        )
        start_epoch = metadata.epoch + 1
        global_step = metadata.global_step
        best_val_cer = metadata.best_val_cer

    vocab_metadata = {
        "size": vocabulary.size,
        "version": vocabulary.version,
        "tokens": list(vocabulary.tokens),
    }

    history: list[EpochMetrics] = []
    for epoch in range(start_epoch, num_epochs):
        epoch_start_time = time.perf_counter()
        batch_sampler = getattr(train_loader, "batch_sampler", None)
        if hasattr(batch_sampler, "set_epoch"):
            batch_sampler.set_epoch(epoch)
        train_loss, global_step = train_one_epoch(
            model=model,
            data_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            max_grad_norm=max_grad_norm,
            global_step=global_step,
        )
        eval_result = evaluate_model(
            model=model,
            data_loader=eval_loader,
            vocabulary=vocabulary,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
        )
        duration_seconds = time.perf_counter() - epoch_start_time
        val_cer = eval_result.report.cer
        is_best = best_val_cer is None or val_cer < best_val_cer
        if is_best:
            best_val_cer = val_cer

        learning_rate = float(optimizer.param_groups[0]["lr"])
        metrics = EpochMetrics(
            epoch=epoch,
            global_step=global_step,
            train_loss=train_loss,
            val_loss=eval_result.loss,
            cer=val_cer,
            no_aerab_cer=eval_result.report.no_aerab_cer,
            wer=eval_result.report.wer,
            line_accuracy=eval_result.report.line_accuracy,
            learning_rate=learning_rate,
            duration_seconds=duration_seconds,
        )
        history.append(metrics)

        if logger is not None:
            logger.log_epoch(metrics)

        if checkpoint_dir is not None:
            save_run_checkpoints(
                checkpoint_dir,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                global_step=global_step,
                best_val_cer=best_val_cer,
                is_best=is_best,
                scaler=scaler,
                config=config_snapshot,
                vocab_metadata=vocab_metadata,
            )

    return history
