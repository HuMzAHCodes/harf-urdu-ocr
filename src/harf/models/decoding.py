# CONCEPT: ctc-loss
"""Greedy CTC path collapse and string decoding utilities.

Concept: ctc-loss. Requirements: FR-08. Tests: TC-09.
Decisions: D-37, D-65.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from harf.data.vocabulary import BLANK_ID, CharacterVocabulary


def collapse_ctc_tokens(
    frame_token_ids: Sequence[int],
    *,
    blank_id: int = BLANK_ID,
) -> list[int]:
    """Collapse consecutive duplicate frame IDs and remove CTC blank symbols (D-65).

    Example: ``[7, 7, 0, 7, 0, 8, 8]`` with ``blank_id=0`` becomes ``[7, 7, 8]``.

    Args:
        frame_token_ids: Frame-by-frame argmax token IDs along the time axis.
        blank_id: CTC blank separator ID (``0`` by default).

    Returns:
        Collapsed list of non-blank token IDs in left-to-right output order.

    Raises:
        ValueError: If ``blank_id < 0``.
    """
    if blank_id < 0:
        raise ValueError(f"blank_id must be >= 0, got {blank_id}")

    collapsed_ids: list[int] = []
    previous_token_id: int | None = None

    for token_id in frame_token_ids:
        current_token_id = int(token_id)
        if current_token_id != previous_token_id and current_token_id != blank_id:
            collapsed_ids.append(current_token_id)
        previous_token_id = current_token_id

    return collapsed_ids


def greedy_ctc_token_sequences(
    logits: torch.Tensor,
    *,
    input_lengths: torch.Tensor | Sequence[int] | None = None,
    blank_id: int = BLANK_ID,
) -> list[list[int]]:
    """Convert batch-first CTC logits into collapsed token ID lists via argmax (D-65).

    Args:
        logits: Unnormalised logits (or log-probabilities) of shape
            ``(batch, time_steps, vocab_size)``.
        input_lengths: Optional valid time-step counts per batch row; frames at indices
            ``>= input_lengths[batch_index]`` are ignored so bucket right-padding
            cannot emit stray characters.
        blank_id: CTC blank index (``0`` by default).

    Returns:
        List of collapsed token ID lists, one per batch element.

    Raises:
        ValueError: If ``logits`` is not 3D, ``blank_id`` is out of range, or
            ``input_lengths`` has wrong length or out-of-bounds entries.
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

    if input_lengths is not None:
        lengths_list = (
            [int(length_value) for length_value in input_lengths.tolist()]
            if isinstance(input_lengths, torch.Tensor)
            else [int(length_value) for length_value in input_lengths]
        )
        if len(lengths_list) != batch_size:
            raise ValueError(
                f"input_lengths length ({len(lengths_list)}) != batch_size ({batch_size})"
            )
        for batch_index, frame_count in enumerate(lengths_list):
            if not 0 <= frame_count <= time_steps:
                raise ValueError(
                    f"input_lengths[{batch_index}]={frame_count} outside [0, {time_steps}]"
                )
    else:
        lengths_list = [time_steps] * batch_size

    frame_predictions = logits.detach().argmax(dim=-1).cpu().tolist()  # (batch, time_steps)
    return [
        collapse_ctc_tokens(
            frame_predictions[batch_index][: lengths_list[batch_index]],
            blank_id=blank_id,
        )
        for batch_index in range(batch_size)
    ]


def greedy_ctc_decode(
    logits: torch.Tensor,
    vocabulary: CharacterVocabulary,
    *,
    input_lengths: torch.Tensor | Sequence[int] | None = None,
    blank_id: int = BLANK_ID,
) -> list[str]:
    """Greedily decode batch-first CTC logits into normalised text strings (FR-08, D-65).

    Args:
        logits: Model output logits of shape ``(batch, time_steps, vocab_size)``.
        vocabulary: Canonical ``CharacterVocabulary`` aligned with ``vocab_size``.
        input_lengths: Optional valid encoder frame counts per batch item so
            right-padded bucket margins are skipped.
        blank_id: CTC blank index (``0`` by default).

    Returns:
        Decoded prediction strings in batch order.

    Raises:
        ValueError: If ``logits.shape[-1] != vocabulary.size`` or inputs are malformed.
    """
    if logits.ndim != 3:
        raise ValueError(
            f"Expected 3D logits (batch, time_steps, vocab_size), got {tuple(logits.shape)}"
        )
    if logits.shape[2] != vocabulary.size:
        raise ValueError(
            f"Logits vocab dimension ({logits.shape[2]}) != vocabulary.size ({vocabulary.size})"
        )

    collapsed_batches = greedy_ctc_token_sequences(
        logits,
        input_lengths=input_lengths,
        blank_id=blank_id,
    )
    return [
        vocabulary.decode(token_ids, strip_special=True, stop_at_eos=False)
        for token_ids in collapsed_batches
    ]
