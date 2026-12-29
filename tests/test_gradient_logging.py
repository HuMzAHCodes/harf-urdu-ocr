# CONCEPT: residual-connections
"""Unit tests for per-layer gradient logging (TC-18) and residual encoder (TC-20).

Concept: residual-connections. Requirements: FR-10. Tests: TC-18, TC-20.
"""

import math

import pytest
import torch

from harf.models.cnn_ctc import CnnCtcModel
from harf.models.cnn_encoder import DEFAULT_DOWNSAMPLE_FACTOR, count_parameters
from harf.models.residual_blocks import ResidualBlock, ResidualCnnLineEncoder
from harf.training.gradient_logging import (
    compare_autopsy_ratios,
    find_non_finite_gradients,
    summarize_gradient_flow,
)
from harf.training.losses import compute_ctc_loss
from harf.training.seed import seed_everything


@pytest.mark.parametrize("width", [128, 512, 1600])
def test_residual_encoder_shape_and_drop_in_ctc_contract(width: int) -> None:
    encoder = ResidualCnnLineEncoder()
    model = CnnCtcModel(vocab_size=88, encoder=encoder)
    images = torch.randn(2, 1, 64, width)

    features = encoder(images)
    logits = model(images)

    assert features.shape == (2, 256, 4, width // DEFAULT_DOWNSAMPLE_FACTOR)
    assert logits.shape == (2, width // DEFAULT_DOWNSAMPLE_FACTOR, 88)
    assert count_parameters(model) < 30_000_000


def test_gradient_logging_extracts_stage_norms_and_detects_non_finite() -> None:
    seed_everything(7)
    encoder = ResidualCnnLineEncoder(stage_channels=(8, 16, 32, 64), blocks_per_stage=2)
    model = CnnCtcModel(vocab_size=12, encoder=encoder)

    images = torch.randn(2, 1, 64, 128)
    logits = model(images)
    loss = compute_ctc_loss(
        logits,
        targets=torch.tensor([5, 6, 7, 8, 9], dtype=torch.long),
        input_lengths=model.compute_output_lengths(torch.tensor([128, 128])),
        target_lengths=torch.tensor([3, 2], dtype=torch.long),
    )
    loss.backward()

    summary = summarize_gradient_flow(
        model,
        group_prefix_depth=3,
        weight_only=True,
        fail_on_non_finite=True,
    )
    assert summary.is_finite
    assert summary.total_norm > 0.0
    assert summary.min_layer_norm > 0.0
    assert summary.first_to_last_ratio is not None and summary.first_to_last_ratio > 0.0
    for expected_group in (
        "encoder.stages.0",
        "encoder.stages.1",
        "encoder.stages.2",
        "encoder.stages.3",
        "classifier",
    ):
        assert expected_group in summary.group_norms
        assert summary.group_norms[expected_group] > 0.0

    # Simulate an exploding NaN gradient and verify detection fails loudly.
    assert model.classifier.weight.grad is not None
    model.classifier.weight.grad[0, 0] = float("nan")
    assert find_non_finite_gradients(model) == ("classifier.weight",)
    with pytest.raises(ValueError, match="Non-finite gradients"):
        summarize_gradient_flow(model, fail_on_non_finite=True)


def test_gradient_logging_rejects_empty_grads() -> None:
    encoder = ResidualCnnLineEncoder(stage_channels=(8, 16, 32, 64), blocks_per_stage=1)
    with pytest.raises(ValueError, match="No populated parameter gradients"):
        summarize_gradient_flow(encoder)


def test_residual_connections_preserve_early_gradient_flow_over_plain_stack() -> None:
    seed_everything(42)
    batch = torch.randn(2, 1, 64, 128)

    plain_encoder = ResidualCnnLineEncoder(
        stage_channels=(16, 32, 64, 128),
        blocks_per_stage=3,
        use_residual=False,
    )
    seed_everything(42)
    residual_encoder = ResidualCnnLineEncoder(
        stage_channels=(16, 32, 64, 128),
        blocks_per_stage=3,
        use_residual=True,
    )

    plain_encoder(batch).pow(2).mean().backward()
    residual_encoder(batch).pow(2).mean().backward()

    plain_summary = summarize_gradient_flow(
        plain_encoder,
        group_prefix_depth=2,
        weight_only=True,
    )
    residual_summary = summarize_gradient_flow(
        residual_encoder,
        group_prefix_depth=2,
        weight_only=True,
    )

    comparison = compare_autopsy_ratios(
        plain_summary.group_norms,
        residual_summary.group_norms,
        early_group="stages.0",
        late_group="stages.3",
    )
    assert comparison["residual_early_norm"] > 0.0
    assert comparison["residual_late_norm"] > 0.0
    # Residual skips keep stage-0 vs stage-3 gradient scale closer to balanced (log-ratio -> 0)
    # instead of compounding BatchNorm Jacobian imbalance across 24 plain conv layers.
    assert abs(math.log(comparison["residual_ratio"])) < abs(math.log(comparison["plain_ratio"]))


def test_residual_block_and_encoder_invalid_config_guards() -> None:
    with pytest.raises(ValueError, match="Channel counts"):
        ResidualBlock(0, 32)
    with pytest.raises(ValueError, match="blocks_per_stage length"):
        ResidualCnnLineEncoder(
            stage_channels=(32, 64),
            blocks_per_stage=(1,),
            pool_kernels=((2, 2), (2, 2)),
        )
    encoder = ResidualCnnLineEncoder(stage_channels=(8, 16, 32, 64), blocks_per_stage=1)
    with pytest.raises(ValueError, match="4D tensor"):
        encoder(torch.randn(1, 64, 128))
    with pytest.raises(ValueError, match="1 input channels"):
        encoder(torch.randn(2, 3, 64, 128))
