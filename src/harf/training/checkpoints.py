# CONCEPT: training-loop
"""Atomic full-state training checkpoint save and exact resume utilities.

Concept: training-loop. Requirements: FR-09. Tests: TC-12.
Decisions: D-21, D-68.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from harf.training.seed import capture_rng_state, restore_rng_state


@dataclass(frozen=True)
class CheckpointMetadata:
    """Scalar and metadata fields restored from a training checkpoint.

    Attributes:
        epoch: Completed (or saved) epoch index.
        global_step: Total optimiser updates completed so far.
        best_val_cer: Best validation CER seen up to this checkpoint, or ``None``.
        config: Optional serialised configuration snapshot.
        vocab_metadata: Optional vocabulary provenance (size, version, tokens).
    """

    epoch: int
    global_step: int
    best_val_cer: float | None
    config: dict[str, Any] | None
    vocab_metadata: dict[str, Any] | None


def _atomic_torch_save(payload: Mapping[str, Any], checkpoint_path: Path) -> Path:
    """Write ``payload`` to a sibling temp file and atomically swap into place (D-68)."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = checkpoint_path.with_name(f"{checkpoint_path.name}.tmp")
    try:
        with temp_path.open("wb") as handle:
            torch.save(dict(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, checkpoint_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
    return checkpoint_path


def save_checkpoint(
    checkpoint_path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    best_val_cer: float | None = None,
    scaler: torch.amp.GradScaler | None = None,
    config: Mapping[str, Any] | None = None,
    vocab_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save complete training state atomically for exact resume (FR-09, TC-12, D-68).

    Args:
        checkpoint_path: Destination ``.pt`` file path.
        model: Model whose ``state_dict`` is saved.
        optimizer: Optimiser whose state (moments, learning rates) is saved.
        epoch: Current epoch index (non-negative).
        global_step: Total optimiser steps completed (non-negative).
        best_val_cer: Best validation CER observed so far, if any.
        scaler: Optional CUDA ``GradScaler`` whose state is persisted when enabled.
        config: Optional config dictionary for reproducibility provenance.
        vocab_metadata: Optional vocabulary metadata (e.g. ``size`` and ``tokens``).

    Returns:
        Path to the committed checkpoint file.

    Raises:
        ValueError: If ``epoch < 0`` or ``global_step < 0``.
    """
    if epoch < 0:
        raise ValueError(f"epoch must be >= 0, got {epoch}")
    if global_step < 0:
        raise ValueError(f"global_step must be >= 0, got {global_step}")

    scaler_state = scaler.state_dict() if scaler is not None else None
    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_cer": float(best_val_cer) if best_val_cer is not None else None,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler_state,
        "rng_state": capture_rng_state(),
        "config": dict(config) if config is not None else None,
        "vocab_metadata": dict(vocab_metadata) if vocab_metadata is not None else None,
    }
    return _atomic_torch_save(payload, checkpoint_path)


def save_run_checkpoints(
    checkpoint_dir: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    best_val_cer: float | None = None,
    is_best: bool = False,
    scaler: torch.amp.GradScaler | None = None,
    config: Mapping[str, Any] | None = None,
    vocab_metadata: Mapping[str, Any] | None = None,
) -> tuple[Path, Path | None]:
    """Save ``last.pt`` and optionally ``best.pt`` inside ``checkpoint_dir`` (D-68).

    Args:
        checkpoint_dir: Directory storing run checkpoints.
        model: Trained model instance.
        optimizer: Optimiser instance.
        epoch: Current epoch index.
        global_step: Completed optimiser updates.
        best_val_cer: Best validation CER tracked so far.
        is_best: If ``True``, also updates ``best.pt``.
        scaler: Optional CUDA ``GradScaler``.
        config: Optional config mapping.
        vocab_metadata: Optional vocabulary metadata mapping.

    Returns:
        Tuple ``(last_path, best_path_or_none)``.
    """
    last_path = save_checkpoint(
        checkpoint_dir / "last.pt",
        model=model,
        optimizer=optimizer,
        epoch=epoch,
        global_step=global_step,
        best_val_cer=best_val_cer,
        scaler=scaler,
        config=config,
        vocab_metadata=vocab_metadata,
    )
    best_path: Path | None = None
    if is_best:
        best_path = save_checkpoint(
            checkpoint_dir / "best.pt",
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            global_step=global_step,
            best_val_cer=best_val_cer,
            scaler=scaler,
            config=config,
            vocab_metadata=vocab_metadata,
        )
    return last_path, best_path


def _infer_model_device(model: nn.Module) -> torch.device | str:
    """Return the device of ``model`` parameters/buffers, defaulting to ``'cpu'``."""
    first_parameter = next(model.parameters(), None)
    if first_parameter is not None:
        return first_parameter.device
    first_buffer = next(model.buffers(), None)
    if first_buffer is not None:
        return first_buffer.device
    return "cpu"


def load_checkpoint(
    checkpoint_path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    restore_rng: bool = True,
    map_location: str | torch.device | None = None,
) -> CheckpointMetadata:
    """Load a checkpoint and restore model, optimiser, scaler, and RNG states (TC-12).

    Args:
        checkpoint_path: Path to an existing ``.pt`` checkpoint written by
            ``save_checkpoint``.
        model: Model instance to populate with saved weights.
        optimizer: Optional optimiser to restore state into.
        scaler: Optional ``GradScaler`` to restore AMP state into.
        restore_rng: If ``True``, restores Python, NumPy, and PyTorch RNG states.
        map_location: Torch device mapping target; defaults to ``model``'s current
            device so GPU/CPU resume places optimiser states on the matching device.

    Returns:
        ``CheckpointMetadata`` containing counters and provenance fields.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
        ValueError: If expected keys are missing from the checkpoint payload.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    resolved_location = map_location if map_location is not None else _infer_model_device(model)
    # Trusted internal training checkpoints store RNG tuple/list snapshots alongside weights.
    payload = torch.load(checkpoint_path, map_location=resolved_location, weights_only=False)

    required_keys = ("epoch", "global_step", "model_state_dict")
    missing_keys = [key for key in required_keys if key not in payload]
    if missing_keys:
        raise ValueError(f"Malformed checkpoint {checkpoint_path}: missing keys {missing_keys}")

    model.load_state_dict(payload["model_state_dict"])

    if optimizer is not None:
        optimizer_state = payload.get("optimizer_state_dict")
        if optimizer_state is None:
            raise ValueError(f"Checkpoint {checkpoint_path} has no optimizer_state_dict")
        optimizer.load_state_dict(optimizer_state)

    if scaler is not None:
        scaler_state = payload.get("scaler_state_dict")
        if scaler_state is not None:
            scaler.load_state_dict(scaler_state)

    if restore_rng and payload.get("rng_state") is not None:
        restore_rng_state(payload["rng_state"])

    raw_best_cer = payload.get("best_val_cer")
    return CheckpointMetadata(
        epoch=int(payload["epoch"]),
        global_step=int(payload["global_step"]),
        best_val_cer=float(raw_best_cer) if raw_best_cer is not None else None,
        config=payload.get("config"),
        vocab_metadata=payload.get("vocab_metadata"),
    )
