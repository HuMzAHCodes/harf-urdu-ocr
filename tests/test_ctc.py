# CONCEPT: ctc-loss
"""Tests for CTC loss, greedy decoding, length validation, and CE-vs-MSE gradients.

Concept: ctc-loss. Requirements: FR-08. Tests: TC-09.
"""

import pytest
import torch
import torch.nn.functional as functional

from harf.data.vocabulary import EOS_ID, PAD_ID, SPECIAL_TOKENS, CharacterVocabulary
from harf.models.cnn_ctc import CnnCtcModel
from harf.models.cnn_encoder import CnnLineEncoder
from harf.models.decoding import collapse_ctc_tokens, greedy_ctc_decode
from harf.training.losses import CtcLossWrapper, compute_ctc_loss


def test_ctc_loss_is_finite_and_falls_to_exact_decode() -> None:
    torch.manual_seed(42)
    vocabulary = CharacterVocabulary((*SPECIAL_TOKENS, "\u0627", "\u0628", "\u062a"))
    encoder = CnnLineEncoder(stage_channels=(16, 32, 64, 64))
    model = CnnCtcModel(vocab_size=vocabulary.size, encoder=encoder)
    criterion = CtcLossWrapper()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    images = torch.randn(2, 1, 64, 128)
    target_texts = ["\u0627\u0627\u0628", "\u0627\u0628\u062a"]
    encoded = [torch.tensor(vocabulary.encode(text), dtype=torch.long) for text in target_texts]
    targets_concat = torch.cat(encoded, dim=0)
    target_lengths = torch.tensor([len(seq) for seq in encoded], dtype=torch.long)
    input_lengths = model.compute_output_lengths(torch.tensor([128, 128], dtype=torch.long))

    loss_history: list[float] = []
    for _step in range(35):
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets_concat, input_lengths, target_lengths)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.detach()))

    assert loss_history[-1] < loss_history[0] * 0.1
    assert loss_history[-1] < 0.2

    model.eval()
    with torch.no_grad():
        predicted = greedy_ctc_decode(
            model(images),
            vocabulary,
            input_lengths=input_lengths,
        )
    assert predicted == target_texts


@pytest.mark.parametrize(
    ("raw_frames", "expected"),
    [
        ([], []),
        ([0, 0, 0], []),
        ([7, 7, 7], [7]),
        ([7, 0, 7], [7, 7]),
        ([0, 5, 5, 0, 5, 6, 6, 0], [5, 5, 6]),
    ],
)
def test_collapse_ctc_tokens_handles_duplicates_and_blanks(
    raw_frames: list[int],
    expected: list[int],
) -> None:
    assert collapse_ctc_tokens(raw_frames) == expected


def test_greedy_ctc_decode_masks_padded_frames_and_ignores_eos() -> None:
    vocabulary = CharacterVocabulary((*SPECIAL_TOKENS, "\u0627", "\u0628", "\u062a"))
    # Frame sequence: 'ا', <eos>, 'ب', then right-padding 'ت' at frame 3 (beyond length 3).
    frame_ids = [5, EOS_ID, 6, 7]
    logits = torch.full((1, len(frame_ids), vocabulary.size), -10.0)
    for time_index, token_id in enumerate(frame_ids):
        logits[0, time_index, token_id] = 10.0

    masked = greedy_ctc_decode(logits, vocabulary, input_lengths=[3])
    unmasked = greedy_ctc_decode(logits, vocabulary)

    assert masked == ["\u0627\u0628"]
    assert unmasked == ["\u0627\u0628\u062a"]


def test_ctc_loss_supports_2d_padded_targets_matching_1d_concat() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 16, 10)
    input_lengths = torch.tensor([16, 12], dtype=torch.long)
    targets_concat = torch.tensor([5, 6, 7, 8, 9], dtype=torch.long)
    targets_padded = torch.tensor([[5, 6, 7], [8, 9, PAD_ID]], dtype=torch.long)
    target_lengths = torch.tensor([3, 2], dtype=torch.long)

    loss_1d = compute_ctc_loss(logits, targets_concat, input_lengths, target_lengths)
    loss_2d = compute_ctc_loss(logits, targets_padded, input_lengths, target_lengths)

    assert torch.allclose(loss_1d, loss_2d)


def test_ctc_loss_validates_lengths_and_bad_shapes() -> None:
    logits = torch.randn(2, 8, 10)
    targets = torch.tensor([5, 6, 7, 8], dtype=torch.long)

    with pytest.raises(ValueError, match="CTC infeasible"):
        compute_ctc_loss(
            logits,
            torch.tensor([5, 6, 7, 8, 9, 5], dtype=torch.long),
            input_lengths=torch.tensor([3, 8], dtype=torch.long),
            target_lengths=torch.tensor([4, 2], dtype=torch.long),
        )
    with pytest.raises(ValueError, match="1D targets length"):
        compute_ctc_loss(
            logits,
            targets,
            input_lengths=torch.tensor([8, 8], dtype=torch.long),
            target_lengths=torch.tensor([2, 1], dtype=torch.long),
        )
    with pytest.raises(ValueError, match="Expected 3D logits"):
        compute_ctc_loss(
            torch.randn(8, 10),
            targets,
            input_lengths=torch.tensor([8, 8], dtype=torch.long),
            target_lengths=torch.tensor([2, 2], dtype=torch.long),
        )

    vocabulary = CharacterVocabulary((*SPECIAL_TOKENS, "\u0627", "\u0628"))
    with pytest.raises(ValueError, match="vocabulary.size"):
        greedy_ctc_decode(logits, vocabulary)


def test_cross_entropy_avoids_sigmoid_mse_gradient_saturation() -> None:
    # Confidently wrong prediction for class 0: z_0 = -6.0, z_1 = 0.0 -> strong mistake.
    mse_logit = torch.tensor([-6.0], requires_grad=True)
    mse_loss = functional.mse_loss(torch.sigmoid(mse_logit), torch.tensor([1.0]))
    mse_loss.backward()

    ce_logits = torch.tensor([[-6.0, 0.0]], requires_grad=True)
    ce_loss = functional.cross_entropy(ce_logits, torch.tensor([0]))
    ce_loss.backward()

    assert mse_logit.grad is not None and ce_logits.grad is not None
    mse_grad_magnitude = float(mse_logit.grad.abs().item())
    ce_grad_magnitude = float(ce_logits.grad[0, 0].abs().item())
    assert mse_grad_magnitude < 0.01
    assert ce_grad_magnitude > 0.90
