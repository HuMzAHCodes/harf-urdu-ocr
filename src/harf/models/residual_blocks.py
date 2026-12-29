# CONCEPT: residual-connections
"""Residual convolutional line encoder and plain-vs-residual ablation blocks.

Concept: residual-connections. Requirements: FR-10. Tests: TC-20.
Decisions: D-04, D-61, D-63, D-71 to D-73.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from harf.models.cnn_encoder import DEFAULT_ENCODER_CHANNELS, DEFAULT_POOL_KERNELS

DEFAULT_BLOCKS_PER_STAGE = 2


class ResidualBlock(nn.Module):
    """Post-activation two-convolution ResNet block with toggleable skip path (D-72, D-73).

    Attributes:
        in_channels: Input feature channel count.
        out_channels: Output feature channel count.
        use_residual: When ``False``, omits the skip connection while keeping identical
            convolutional layers so ``TC-20`` isolates residual gradient flow cleanly.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        use_residual: bool = True,
    ) -> None:
        """Initialise two 3x3 Conv+BN layers and optional 1x1 projection shortcut."""
        super().__init__()
        if in_channels < 1 or out_channels < 1:
            raise ValueError(
                f"Channel counts must be >= 1, got in={in_channels}, out={out_channels}"
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_residual = use_residual

        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu1 = nn.ReLU(inplace=False)
        self.conv2 = nn.Conv2d(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu_out = nn.ReLU(inplace=False)

        if not use_residual:
            self.shortcut: nn.Module = nn.Identity()
        elif in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Apply two 3x3 convolutions with optional additive skip connection."""
        residual_branch = self.relu1(self.bn1(self.conv1(features)))
        residual_branch = self.bn2(self.conv2(residual_branch))
        if self.use_residual:
            residual_branch = residual_branch + self.shortcut(features)
        return self.relu_out(residual_branch)


class ResidualCnnLineEncoder(nn.Module):
    """Four-stage residual line encoder mapping ``(B, 1, 64, W)`` to ``(B, 256, 4, W // 4)``.

    Drop-in replacement for Phase 1 ``CnnLineEncoder`` preserving height ``4`` (D-04) and
    horizontal downsample factor ``4`` while expanding depth to ``16`` convolutional layers
    across ``4`` residual stages (D-71).

    Attributes:
        input_channels: Expected input image channels (``1`` for grayscale).
        output_channels: Final stage channel width (``256`` by default).
        height_downsample_factor: Product of vertical pool strides (``16``).
        width_downsample_factor: Product of horizontal pool strides (``4``).
        use_residual: Whether skip connections are active across blocks (D-73).
        stages: Ordered ``nn.Sequential`` container of stage blocks and ``MaxPool2d``.
    """

    def __init__(
        self,
        input_channels: int = 1,
        stage_channels: Sequence[int] = DEFAULT_ENCODER_CHANNELS,
        blocks_per_stage: int | Sequence[int] = DEFAULT_BLOCKS_PER_STAGE,
        pool_kernels: Sequence[tuple[int, int]] = DEFAULT_POOL_KERNELS,
        *,
        use_residual: bool = True,
    ) -> None:
        """Build residual stages and apply explicit He normal initialisation (D-63, D-71).

        Args:
            input_channels: Input image channel count.
            stage_channels: Output channels per stage.
            blocks_per_stage: Number of ``ResidualBlock`` instances per stage (int or per-stage).
            pool_kernels: Asymmetric ``(height, width)`` pooling strides per stage.
            use_residual: Toggle skip connections across all residual blocks (D-73).

        Raises:
            ValueError: If stage lengths, block counts, channels, or pools are invalid.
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

        block_counts = (
            (blocks_per_stage,) * len(stage_channels)
            if isinstance(blocks_per_stage, int)
            else tuple(blocks_per_stage)
        )
        if len(block_counts) != len(stage_channels):
            raise ValueError(
                f"blocks_per_stage length ({len(block_counts)}) must match "
                f"stage_channels ({len(stage_channels)})."
            )

        self.input_channels = input_channels
        self.stage_channels = tuple(stage_channels)
        self.blocks_per_stage = block_counts
        self.pool_kernels = tuple(pool_kernels)
        self.output_channels = self.stage_channels[-1]
        self.use_residual = use_residual

        height_factor = 1
        width_factor = 1
        stage_modules: list[nn.Sequential] = []
        previous_channels = input_channels

        for stage_index, (channel_count, block_count, pool_kernel) in enumerate(
            zip(self.stage_channels, block_counts, self.pool_kernels, strict=True)
        ):
            if channel_count < 1:
                raise ValueError(
                    f"stage_channels[{stage_index}] must be >= 1, got {channel_count}"
                )
            if block_count < 1:
                raise ValueError(
                    f"blocks_per_stage[{stage_index}] must be >= 1, got {block_count}"
                )
            pool_height, pool_width = pool_kernel
            if pool_height < 1 or pool_width < 1:
                raise ValueError(
                    f"pool_kernels[{stage_index}] entries must be >= 1, got {pool_kernel}"
                )
            height_factor *= pool_height
            width_factor *= pool_width

            stage_layers: list[nn.Module] = []
            for _block_index in range(block_count):
                stage_layers.append(
                    ResidualBlock(
                        previous_channels,
                        channel_count,
                        use_residual=use_residual,
                    )
                )
                previous_channels = channel_count
            stage_layers.append(nn.MaxPool2d(kernel_size=pool_kernel, stride=pool_kernel))
            stage_modules.append(nn.Sequential(*stage_layers))

        self.height_downsample_factor = height_factor
        self.width_downsample_factor = width_factor
        self.stages = nn.Sequential(*stage_modules)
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
        """Encode grayscale line images into residual spatial feature grids.

        Args:
            images: Float tensor of shape ``(batch, input_channels, height, width)``.

        Returns:
            Feature tensor of shape ``(batch, output_channels, height // 16, width // 4)``
            when using default pooling.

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
