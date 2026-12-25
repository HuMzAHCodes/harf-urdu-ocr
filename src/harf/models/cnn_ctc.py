# CONCEPT: cnn-line-encoder
"""Phase 1 CNN + CTC linear head for Urdu line recognition.

Concept: cnn-line-encoder. Requirements: FR-08. Tests: TC-10.
Decisions: D-04, D-05, D-37, D-61 to D-63.
"""

from __future__ import annotations

import torch
from torch import nn

from harf.models.cnn_encoder import CnnLineEncoder


class CnnCtcModel(nn.Module):
    """Minimal Phase 1 OCR model: CNN encoder, mean height collapse, and linear CTC head.

    Maps preprocessed grayscale lines ``(batch, 1, 64, width)`` to frame-level character
    logits ``(batch, width // 4, vocab_size)``. The caller passes ``vocab_size =
    vocabulary.size`` directly because ``Vocabulary`` already reserves ID ``0`` for
    the CTC ``<blank>`` symbol (D-37, D-62).

    Attributes:
        vocab_size: Total output classes including ``<blank>`` at index ``0``.
        encoder: Convolutional feature extractor returning ``(B, C, 4, W // 4)``.
        classifier: Linear projection from encoder channels to ``vocab_size`` logits.
    """

    def __init__(
        self,
        vocab_size: int,
        encoder: CnnLineEncoder | None = None,
    ) -> None:
        """Initialise the CNN encoder and CTC projection head.

        Args:
            vocab_size: Total number of output classes including CTC ``<blank>``.
            encoder: Optional pre-built ``CnnLineEncoder`` instance; constructs the
                default 4-stage encoder when ``None``.

        Raises:
            ValueError: If ``vocab_size < 2`` (must include at least ``<blank>`` plus
                one symbol).
        """
        super().__init__()
        if vocab_size < 2:
            raise ValueError(
                f"vocab_size must be >= 2 (blank + >=1 character), got {vocab_size}"
            )

        self.vocab_size = vocab_size
        self.encoder = encoder if encoder is not None else CnnLineEncoder()
        self.classifier = nn.Linear(self.encoder.output_channels, self.vocab_size)
        self._initialise_head()

    def _initialise_head(self) -> None:
        """Initialise linear CTC output weights cleanly with zero biases."""
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    @property
    def width_downsample_factor(self) -> int:
        """Return horizontal downsampling factor of the underlying encoder."""
        return self.encoder.width_downsample_factor

    def compute_output_lengths(self, input_widths: torch.Tensor) -> torch.Tensor:
        """Convert pixel image widths to downsampled CTC frame counts.

        Args:
            input_widths: 1D integer tensor of valid pixel widths ``(batch,)``.

        Returns:
            1D ``torch.long`` tensor of time-step counts ``(batch,)``.

        Raises:
            ValueError: If ``input_widths`` is not 1D or has entries below the encoder
                horizontal downsample factor.
        """
        if input_widths.ndim != 1:
            raise ValueError(
                f"Expected 1D tensor of input_widths, got shape {tuple(input_widths.shape)}"
            )
        if input_widths.numel() > 0 and bool((input_widths < self.width_downsample_factor).any()):
            raise ValueError(
                f"All input_widths must be >= {self.width_downsample_factor}"
            )
        return torch.div(
            input_widths,
            self.width_downsample_factor,
            rounding_mode="floor",
        ).to(dtype=torch.long)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Run forward pass from line images to batch-first CTC logits.

        Args:
            images: Preprocessed float tensor ``(batch, input_channels, height, width)``.

        Returns:
            Unnormalised character logits of shape ``(batch, time_steps, vocab_size)``,
            where ``time_steps = width // encoder.width_downsample_factor``.
        """
        spatial_features = self.encoder(images)  # (batch, channels, height, time_steps)
        sequence_features = spatial_features.mean(dim=2)  # (batch, channels, time_steps)
        time_first_features = sequence_features.transpose(1, 2)  # (batch, time_steps, channels)
        logits = self.classifier(time_first_features)  # (batch, time_steps, vocab_size)
        return logits
