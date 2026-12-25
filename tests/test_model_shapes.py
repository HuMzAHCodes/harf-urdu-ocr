# CONCEPT: cnn-line-encoder
"""Shape, parameter efficiency, initialisation, and gradient tests for Phase 1 CNN+CTC.

Concept: cnn-line-encoder. Requirements: FR-08. Tests: TC-10.
"""

import math

import pytest
import torch
from torch import nn

from harf.data.preprocessing import DEFAULT_DOWNSAMPLE_FACTOR, DEFAULT_TARGET_HEIGHT
from harf.models.cnn_ctc import CnnCtcModel
from harf.models.cnn_encoder import (
    DEFAULT_ENCODER_OUTPUT_HEIGHT,
    CnnLineEncoder,
    compute_output_width,
    count_parameters,
    estimate_linear_baseline_parameters,
)


@pytest.mark.parametrize("width", [128, 256, 512, 1024, 1600])
def test_encoder_output_shape_across_bucket_widths(width: int) -> None:
    encoder = CnnLineEncoder()
    batch_size = 2
    images = torch.randn(batch_size, 1, DEFAULT_TARGET_HEIGHT, width)

    features = encoder(images)

    expected_width = compute_output_width(width, DEFAULT_DOWNSAMPLE_FACTOR)
    assert features.shape == (
        batch_size,
        encoder.output_channels,
        DEFAULT_ENCODER_OUTPUT_HEIGHT,
        expected_width,
    )
    assert torch.isfinite(features).all()


@pytest.mark.parametrize(
    ("batch_size", "width", "vocab_size"),
    [
        (1, 128, 105),
        (4, 256, 105),
        (2, 640, 110),
        (1, 1600, 105),
    ],
)
def test_cnn_ctc_output_shape_matches_vocab_size(
    batch_size: int,
    width: int,
    vocab_size: int,
) -> None:
    model = CnnCtcModel(vocab_size=vocab_size)
    images = torch.randn(batch_size, 1, DEFAULT_TARGET_HEIGHT, width)

    logits = model(images)

    assert logits.shape == (batch_size, width // DEFAULT_DOWNSAMPLE_FACTOR, vocab_size)
    assert torch.isfinite(logits).all()


def test_compute_output_lengths_matches_downsample_factor() -> None:
    model = CnnCtcModel(vocab_size=105)
    input_widths = torch.tensor([128, 320, 512, 1600], dtype=torch.int64)

    output_lengths = model.compute_output_lengths(input_widths)

    assert output_lengths.dtype == torch.long
    assert output_lengths.tolist() == [32, 80, 128, 400]


def test_cnn_parameter_efficiency_vs_mlp_and_budget() -> None:
    vocab_size = 105
    model = CnnCtcModel(vocab_size=vocab_size)

    encoder_params = count_parameters(model.encoder)
    total_params = count_parameters(model)
    mlp_params = estimate_linear_baseline_parameters(
        input_height=DEFAULT_TARGET_HEIGHT,
        reference_width=1600,
        hidden_units=256,
        output_classes=vocab_size,
    )

    assert encoder_params == 388_320
    assert total_params == 415_305
    assert total_params < 30_000_000
    assert total_params < 0.02 * mlp_params


def test_he_init_and_no_conv_bias_before_batchnorm() -> None:
    torch.manual_seed(0)
    encoder = CnnLineEncoder()

    conv_layers = [module for module in encoder.modules() if isinstance(module, nn.Conv2d)]
    norm_layers = [module for module in encoder.modules() if isinstance(module, nn.BatchNorm2d)]

    assert len(conv_layers) == 4
    assert len(norm_layers) == 4

    for conv_layer in conv_layers:
        assert conv_layer.bias is None
        fan_out = conv_layer.out_channels * conv_layer.kernel_size[0] * conv_layer.kernel_size[1]
        expected_std = math.sqrt(2.0 / fan_out)
        measured_std = float(conv_layer.weight.detach().std())
        assert measured_std == pytest.approx(expected_std, rel=0.25)

    for norm_layer in norm_layers:
        assert torch.allclose(norm_layer.weight, torch.ones_like(norm_layer.weight))
        assert torch.allclose(norm_layer.bias, torch.zeros_like(norm_layer.bias))


def test_backward_gradients_are_finite_and_nonzero_across_stages() -> None:
    torch.manual_seed(7)
    model = CnnCtcModel(vocab_size=105)
    images = torch.randn(2, 1, DEFAULT_TARGET_HEIGHT, 256)

    logits = model(images)
    loss = logits.pow(2).mean()
    loss.backward()

    first_conv = model.encoder.stages[0][0]
    assert isinstance(first_conv, nn.Conv2d)
    assert first_conv.weight.grad is not None
    assert torch.isfinite(first_conv.weight.grad).all()
    assert float(first_conv.weight.grad.abs().sum()) > 0.0

    assert model.classifier.weight.grad is not None
    assert torch.isfinite(model.classifier.weight.grad).all()
    assert float(model.classifier.weight.grad.abs().sum()) > 0.0


def test_invalid_inputs_and_configs_raise_value_error() -> None:
    encoder = CnnLineEncoder()
    with pytest.raises(ValueError, match="4D tensor"):
        encoder(torch.randn(1, 64, 128))
    with pytest.raises(ValueError, match="1 input channels"):
        encoder(torch.randn(2, 3, 64, 128))
    with pytest.raises(ValueError, match="Input height"):
        encoder(torch.randn(2, 1, 8, 128))
    with pytest.raises(ValueError, match="Input width"):
        encoder(torch.randn(2, 1, 64, 2))
    with pytest.raises(ValueError, match="equal length"):
        CnnLineEncoder(stage_channels=(32, 64), pool_kernels=((2, 2),))
    with pytest.raises(ValueError, match="vocab_size must be >= 2"):
        CnnCtcModel(vocab_size=1)
