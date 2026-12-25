# CONCEPT: ctc-loss
"""CTC loss computation and length validation for unaligned sequence training.

Concept: ctc-loss. Requirements: FR-08. Tests: TC-09.
Decisions: D-37, D-55, D-62, D-64, D-66.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as functional
from torch import nn

from harf.data.vocabulary import BLANK_ID

CtcReduction = Literal["none", "mean", "sum"]


def validate_ctc_inputs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    *,
    blank_id: int = BLANK_ID,
    validate_lengths: bool = True,
) -> None:
    """Validate shapes, dtypes, blank ID, and CTC length feasibility (D-64).

    Args:
        logits: Unnormalised predictions of shape ``(batch, time_steps, vocab_size)``.
        targets: Target token IDs of shape ``(sum_target_lengths,)`` or
            ``(batch, max_target_length)``.
        input_lengths: 1D tensor of valid encoder time steps ``(batch,)``.
        target_lengths: 1D tensor of target sequence lengths ``(batch,)``.
        blank_id: CTC blank class index (``0`` from ``CharacterVocabulary``).
        validate_lengths: If ``True``, requires ``input_lengths >= target_lengths`` for
            every sample so infeasible rows raise instead of masking bugs.

    Raises:
        ValueError: If any tensor rank, batch size, length bound, or blank ID is invalid.
    """
    if logits.ndim != 3:
        raise ValueError(
            f"Expected 3D logits (batch, time_steps, vocab_size), got {tuple(logits.shape)}"
        )
    batch_size, time_steps, vocab_size = logits.shape
    if batch_size < 1 or time_steps < 1 or vocab_size < 2:
        raise ValueError(
            f"Invalid logits dimensions {tuple(logits.shape)}; require batch>=1, T>=1, V>=2"
        )
    if not 0 <= blank_id < vocab_size:
        raise ValueError(f"blank_id ({blank_id}) out of range for vocab_size={vocab_size}")

    if input_lengths.ndim != 1 or input_lengths.shape[0] != batch_size:
        raise ValueError(
            f"input_lengths must have shape ({batch_size},), got {tuple(input_lengths.shape)}"
        )
    if target_lengths.ndim != 1 or target_lengths.shape[0] != batch_size:
        raise ValueError(
            f"target_lengths must have shape ({batch_size},), got {tuple(target_lengths.shape)}"
        )
    if targets.ndim not in (1, 2):
        raise ValueError(
            f"targets must be 1D (concatenated) or 2D (padded), got {tuple(targets.shape)}"
        )

    if bool((input_lengths < 1).any()) or bool((input_lengths > time_steps).any()):
        raise ValueError(
            f"All input_lengths must lie in [1, {time_steps}], got {input_lengths.tolist()}"
        )
    if bool((target_lengths < 1).any()):
        raise ValueError(f"All target_lengths must be >= 1, got {target_lengths.tolist()}")

    expected_total_targets = int(target_lengths.sum().item())
    if targets.ndim == 1 and targets.numel() != expected_total_targets:
        raise ValueError(
            f"1D targets length ({targets.numel()}) != sum(target_lengths) "
            f"({expected_total_targets})"
        )
    if targets.ndim == 2:
        if targets.shape[0] != batch_size:
            raise ValueError(
                f"2D targets batch ({targets.shape[0]}) != logits batch ({batch_size})"
            )
        max_target_length = int(target_lengths.max().item())
        if targets.shape[1] < max_target_length:
            raise ValueError(
                f"2D targets width ({targets.shape[1]}) < max(target_lengths) ({max_target_length})"
            )

    if validate_lengths:
        infeasible_mask = input_lengths < target_lengths
        if bool(infeasible_mask.any()):
            bad_index = int(infeasible_mask.nonzero(as_tuple=False)[0].item())
            raise ValueError(
                f"CTC infeasible at sample {bad_index}: "
                f"input_length={int(input_lengths[bad_index].item())} < "
                f"target_length={int(target_lengths[bad_index].item())}"
            )


def compute_ctc_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    *,
    blank_id: int = BLANK_ID,
    reduction: CtcReduction = "mean",
    zero_infinity: bool = True,
    validate_lengths: bool = True,
) -> torch.Tensor:
    """Compute CTC loss from batch-first unnormalised model logits (FR-08, TC-09).

    Casts logits to ``float32`` before ``log_softmax`` so mixed-precision forward passes
    stay numerically stable inside ``CTCLoss``.

    Args:
        logits: Unnormalised logits ``(batch, time_steps, vocab_size)``.
        targets: Target IDs ``(sum_target_lengths,)`` or ``(batch, max_target_length)``.
        input_lengths: Valid encoder frame counts per batch item ``(batch,)``.
        target_lengths: Target character counts per batch item ``(batch,)``.
        blank_id: CTC blank index in ``[0, vocab_size)`` (``0`` by default).
        reduction: PyTorch CTC reduction (``"mean"``, ``"sum"``, or ``"none"``).
        zero_infinity: Replace infinite loss entries and zero their gradients (D-64).
        validate_lengths: Assert ``input_lengths >= target_lengths`` before loss (D-64).

    Returns:
        Scalar loss tensor (for ``"mean"``/``"sum"``) or ``(batch,)`` tensor for ``"none"``.
    """
    validate_ctc_inputs(
        logits=logits,
        targets=targets,
        input_lengths=input_lengths,
        target_lengths=target_lengths,
        blank_id=blank_id,
        validate_lengths=validate_lengths,
    )

    # Convert (batch, time_steps, vocab_size) -> float32 log-probs (time_steps, batch, vocab_size).
    log_probabilities = functional.log_softmax(logits.float(), dim=-1)  # (B, T, V)
    time_first_log_probabilities = log_probabilities.transpose(0, 1)  # (T, B, V)

    loss_fn = nn.CTCLoss(blank=blank_id, reduction=reduction, zero_infinity=zero_infinity)
    loss = loss_fn(
        time_first_log_probabilities,
        targets.to(dtype=torch.long),
        input_lengths.to(dtype=torch.long),
        target_lengths.to(dtype=torch.long),
    )
    return loss


class CtcLossWrapper(nn.Module):
    """Stateful ``nn.Module`` wrapper around ``compute_ctc_loss`` for training loops.

    Attributes:
        blank_id: CTC blank token ID (``0`` by default).
        reduction: Reduction mode passed to ``nn.CTCLoss``.
        zero_infinity: Whether ``nn.CTCLoss`` zeroes infinite losses.
        validate_lengths: Whether to validate ``input_lengths >= target_lengths`` upfront.
    """

    def __init__(
        self,
        *,
        blank_id: int = BLANK_ID,
        reduction: CtcReduction = "mean",
        zero_infinity: bool = True,
        validate_lengths: bool = True,
    ) -> None:
        """Store CTC loss configuration."""
        super().__init__()
        if blank_id < 0:
            raise ValueError(f"blank_id must be >= 0, got {blank_id}")
        self.blank_id = blank_id
        self.reduction = reduction
        self.zero_infinity = zero_infinity
        self.validate_lengths = validate_lengths

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute validated CTC loss on batch-first logits."""
        return compute_ctc_loss(
            logits=logits,
            targets=targets,
            input_lengths=input_lengths,
            target_lengths=target_lengths,
            blank_id=self.blank_id,
            reduction=self.reduction,
            zero_infinity=self.zero_infinity,
            validate_lengths=self.validate_lengths,
        )
