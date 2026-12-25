# CONCEPT: cnn-line-encoder
"""Convolutional line encoder for high-resolution Urdu text recognition.

Concept: cnn-line-encoder. Requirements: FR-08. Tests: TC-10.
Decisions: D-04, D-05, D-61, D-63.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from harf.data.preprocessing import DEFAULT_DOWNSAMPLE_FACTOR, DEFAULT_TARGET_HEIGHT

DEFAULT_ENCODER_CHANNELS: tuple[int, ...] = (32, 64, 128, 256)
DEFAULT_POOL_KERNELS: tuple[tuple[int, int], ...] = ((2, 2), (2, 2), (2, 1), (2, 1))
DEFAULT_ENCODER_OUTPUT_HEIGHT: int = DEFAULT_TARGET_HEIGHT // 16


def count_parameters(module: nn.Module, *, trainable_only: bool = False) -> int:
    """Count scalar parameters in a PyTorch module.

    Args:
        module: PyTorch module whose parameters will be summed.
        trainable_only: If ``True``, count only parameters with ``requires_grad``.

    Returns:
        Total number of scalar weights and biases.
    """
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if not trainable_only or parameter.requires_grad
    )


def estimate_linear_baseline_parameters(
    input_height: int,
    reference_width: int,
    hidden_units: int,
    output_classes: int,
) -> int:
    """Compute parameters of a one-hidden-layer MLP baseline on flattened line images.

    Used to contrast fully-connected parameter growth against spatial weight sharing
    in ``CnnLineEncoder``.

    Args:
        input_height: Fixed input image height in pixels.
        reference_width: Fixed input image width in pixels required by an MLP.
        hidden_units: Number of hidden perceptrons in the dense layer.
        output_classes: Number of output logits.

    Returns:
        Exact parameter count ``(in * hidden + hidden) + (hidden * out + out)``.

    Raises:
        ValueError: If any dimension is smaller than ``1``.
    """
    if min(input_height, reference_width, hidden_units, output_classes) < 1:
        raise ValueError("All MLP dimensions must be >= 1.")
    flattened_inputs = input_height * reference_width
    first_layer_parameters = flattened_inputs * hidden_units + hidden_units
    output_layer_parameters = hidden_units * output_classes + output_classes
    return first_layer_parameters + output_layer_parameters


def compute_output_width(
    input_width: int,
    downsample_factor: int = DEFAULT_DOWNSAMPLE_FACTOR,
) -> int:
    """Compute encoder feature width after horizontal pooling.

    Args:
        input_width: Preprocessed image width in pixels.
        downsample_factor: Horizontal stride factor (``4`` by default).

    Returns:
        Downsampled width ``input_width // downsample_factor``.

    Raises:
        ValueError: If ``downsample_factor < 1`` or ``input_width < downsample_factor``.
    """
    if downsample_factor < 1:
        raise ValueError(f"downsample_factor must be >= 1, got {downsample_factor}")
    if input_width < downsample_factor:
        raise ValueError(
            f"input_width ({input_width}) must be >= downsample_factor ({downsample_factor})"
        )
    return input_width // downsample_factor


class CnnLineEncoder(nn.Module):
    """Four-stage CNN encoder mapping ``(B, 1, 64, W)`` to ``(B, C, 4, W // 4)`` (D-61).

    Each stage applies ``Conv2d(3x3, padding=1, bias=False) -> BatchNorm2d -> ReLU``
    followed by ``MaxPool2d`` with asymmetric height/width kernels. Preserving output
    height ``4`` allows Phase 4/5 attention decoders to reuse this backbone (D-04).

    Attributes:
        input_channels: Expected input image channels (``1`` for grayscale).
        output_channels: Feature map channel count after the final stage (``256``).
        height_downsample_factor: Product of vertical pool strides (``16``).
        width_downsample_factor: Product of horizontal pool strides (``4``).
        stages: Ordered ``nn.Sequential`` stack of convolutional feature blocks.
    """

    def __init__(
        self,
        input_channels: int = 1,
        stage_channels: Sequence[int] = DEFAULT_ENCODER_CHANNELS,
        pool_kernels: Sequence[tuple[int, int]] = DEFAULT_POOL_KERNELS,
    ) -> None:
        """Initialise convolutional stages with explicit He normal initialisation.

        Args:
            input_channels: Number of channels in the input image batch.
            stage_channels: Output channels for each convolutional stage.
            pool_kernels: ``(height_stride, width_stride)`` pooling kernel per stage.

        Raises:
            ValueError: If channels or kernels are empty, mismatched, or non-positive.
        """
        super().__init__()
        if input_channels < 1:
            raise ValueError(f"input_channels must be >= 1, got {input_channels}")
        if not stage_channels:
            raise ValueError("stage_channels must not be empty.")
        if len(stage_channels) != len(pool_kernels):
            raise ValueError(
                f"stage_channels ({len(stage_channels)}) and pool_kernels "
                f"({len(pool_kernels)}) must have equal length."
            )

        self.input_channels = input_channels
        self.stage_channels = tuple(stage_channels)
        self.pool_kernels = tuple(pool_kernels)
        self.output_channels = self.stage_channels[-1]

        height_factor = 1
        width_factor = 1
        blocks: list[nn.Sequential] = []
        previous_channels = input_channels

        for stage_index, (channel_count, pool_kernel) in enumerate(
            zip(self.stage_channels, self.pool_kernels, strict=True)
        ):
            if channel_count < 1:
                raise ValueError(
                    f"stage_channels[{stage_index}] must be >= 1, got {channel_count}"
                )
            pool_height, pool_width = pool_kernel
            if pool_height < 1 or pool_width < 1:
                raise ValueError(
                    f"pool_kernels[{stage_index}] entries must be >= 1, got {pool_kernel}"
                )
            height_factor *= pool_height
            width_factor *= pool_width

            blocks.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels=previous_channels,
                        out_channels=channel_count,
                        kernel_size=3,
                        padding=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(channel_count),
                    nn.ReLU(inplace=False),
                    nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_kernel),
                )
            )
            previous_channels = channel_count

        self.height_downsample_factor = height_factor
        self.width_downsample_factor = width_factor
        self.stages = nn.Sequential(*blocks)
        self._initialise_weights()

    def _initialise_weights(self) -> None:
        """Apply He normal init to Conv2d layers and identity init to BatchNorm2d (D-63)."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode grayscale line images into spatial feature grids.

        Args:
            images: Float tensor of shape ``(batch, input_channels, height, width)``.

        Returns:
            Feature tensor of shape ``(batch, output_channels, out_height, out_width)``,
            where ``out_height = height // height_downsample_factor`` and
            ``out_width = width // width_downsample_factor``.

        Raises:
            ValueError: If input rank, channels, or spatial dimensions are invalid.
        """
        if images.ndim != 4:
            raise ValueError(
                f"Expected 4D tensor (batch, channels, height, width), got {tuple(images.shape)}"
            )
        if images.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, got {images.shape[1]}"
            )
        if images.shape[2] < self.height_downsample_factor:
            raise ValueError(
                f"Input height {images.shape[2]} must be >= {self.height_downsample_factor}"
            )
        if images.shape[3] < self.width_downsample_factor:
            raise ValueError(
                f"Input width {images.shape[3]} must be >= {self.width_downsample_factor}"
            )

        features = self.stages(images)  # (batch, output_channels, H // 16, W // 4)
        return features
