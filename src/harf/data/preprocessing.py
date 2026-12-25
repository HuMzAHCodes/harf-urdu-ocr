"""Line image preprocessing (grayscale, resize, RTL mirror, pad, scale) and CTC checks.

Concept: line-image-preprocessing. Requirements: FR-04. Tests: TC-07.
Decisions: D-06, D-47 to D-50.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

DEFAULT_TARGET_HEIGHT = 64
DEFAULT_MAX_WIDTH = 1600
DEFAULT_ALIGN_MULTIPLE = 4
DEFAULT_PAD_PIXEL_VALUE = 255
DEFAULT_DOWNSAMPLE_FACTOR = 4


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for preprocessing raw line images into model tensors.

    Attributes:
        target_height: Fixed output height in pixels (64 by default).
        max_width: Maximum allowed output width in pixels (1600 by default).
        align_multiple: Width alignment multiple used when ``target_width`` is None.
        pad_pixel_value: Grayscale value (0..255) used for right-padding (255 = white).
        mirror_horizontally: Whether to flip horizontally so RTL Urdu runs LTR.
    """

    target_height: int = DEFAULT_TARGET_HEIGHT
    max_width: int = DEFAULT_MAX_WIDTH
    align_multiple: int = DEFAULT_ALIGN_MULTIPLE
    pad_pixel_value: int = DEFAULT_PAD_PIXEL_VALUE
    mirror_horizontally: bool = True

    def __post_init__(self) -> None:
        """Validate preprocessing dimensions and padding intensity."""
        if self.target_height < 1:
            raise ValueError(f"target_height must be >= 1, got {self.target_height}")
        if self.max_width < 1:
            raise ValueError(f"max_width must be >= 1, got {self.max_width}")
        if self.align_multiple < 1:
            raise ValueError(f"align_multiple must be >= 1, got {self.align_multiple}")
        if not 0 <= self.pad_pixel_value <= 255:
            raise ValueError(
                f"pad_pixel_value must be in [0, 255], got {self.pad_pixel_value}"
            )


def compute_scaled_width(
    original_width: int,
    original_height: int,
    *,
    target_height: int = DEFAULT_TARGET_HEIGHT,
    max_width: int = DEFAULT_MAX_WIDTH,
) -> int:
    """Compute aspect-preserving resized width clamped to ``max_width``.

    Args:
        original_width: Source image width in pixels.
        original_height: Source image height in pixels.
        target_height: Fixed target height in pixels.
        max_width: Maximum allowed output width in pixels.

    Returns:
        Scaled width in ``[1, max_width]``.

    Raises:
        ValueError: If dimensions or bounds are not positive integers.
    """
    if original_width < 1 or original_height < 1:
        raise ValueError(
            f"Image dimensions must be positive, got ({original_width}, {original_height})"
        )
    if target_height < 1 or max_width < 1:
        raise ValueError(
            f"Target bounds must be positive, got height={target_height}, max_width={max_width}"
        )

    aspect_scaled_width = max(1, round(original_width * (target_height / original_height)))
    return min(aspect_scaled_width, max_width)


def align_width(
    width: int,
    *,
    align_multiple: int = DEFAULT_ALIGN_MULTIPLE,
    max_width: int = DEFAULT_MAX_WIDTH,
) -> int:
    """Round ``width`` up to the nearest ``align_multiple`` without exceeding ``max_width``.

    Args:
        width: Unpadded line width in pixels.
        align_multiple: Positive alignment stride (matches CNN downsampling).
        max_width: Upper width limit in pixels.

    Returns:
        Aligned width in ``[width, max_width]``.

    Raises:
        ValueError: If ``width < 1``, ``align_multiple < 1``, or ``width > max_width``.
    """
    if width < 1 or align_multiple < 1 or width > max_width:
        raise ValueError(
            f"Invalid width alignment inputs: width={width}, "
            f"align_multiple={align_multiple}, max_width={max_width}"
        )

    aligned_width = ((width + align_multiple - 1) // align_multiple) * align_multiple
    return min(aligned_width, max_width)


# CONCEPT: line-image-preprocessing
def preprocess_line_image(
    image: Image.Image,
    target_width: int | None = None,
    config: PreprocessConfig | None = None,
) -> torch.Tensor:
    """Preprocess one line image into a float32 tensor ``(1, height, width)``.

    Pipeline (FR-04, D-06, D-47 to D-50):
        1. Convert to grayscale (``"L"``), dark ink on light background.
        2. Resize with ``BICUBIC`` to ``height=64``, aspect preserved and capped at ``1600``.
        3. Mirror horizontally so RTL Urdu text reads left-to-right along width.
        4. Right-pad with paper white (``255``) to ``target_width`` or multiple of ``4``.
        5. Scale ``[0, 255]`` to ``[-1.0, 1.0]`` as ``torch.float32``.

    Args:
        image: Input PIL line image in any mode (e.g. ``"L"``, ``"RGB"``, ``"RGBA"``).
        target_width: Optional exact padded width (used by width bucketing). When None,
            aligns the scaled width up to ``config.align_multiple``.
        config: Optional ``PreprocessConfig`` overrides.

    Returns:
        Float32 tensor of shape ``(1, target_height, padded_width)`` with values in
        ``[-1.0, 1.0]`` where ``-1.0`` is black ink and ``+1.0`` is white paper/padding.

    Raises:
        ValueError: If image dimensions are zero or ``target_width`` is invalid.
    """
    if image.width < 1 or image.height < 1:
        raise ValueError(f"Image must have positive size, got {image.size}")

    preprocess_config = config or PreprocessConfig()
    grayscale_image = image.convert("L")

    scaled_width = compute_scaled_width(
        grayscale_image.width,
        grayscale_image.height,
        target_height=preprocess_config.target_height,
        max_width=preprocess_config.max_width,
    )
    resized_image = grayscale_image.resize(
        (scaled_width, preprocess_config.target_height),
        resample=Image.Resampling.BICUBIC,
    )

    # Mirror before padding so the start of the Urdu line stays at column 0 and
    # white right-padding always sits after the end of the text (D-06, D-47).
    if preprocess_config.mirror_horizontally:
        resized_image = resized_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    if target_width is not None:
        if target_width < scaled_width or target_width > preprocess_config.max_width:
            raise ValueError(
                f"target_width must be in [{scaled_width}, {preprocess_config.max_width}], "
                f"got {target_width}"
            )
        padded_width = target_width
    else:
        padded_width = align_width(
            scaled_width,
            align_multiple=preprocess_config.align_multiple,
            max_width=preprocess_config.max_width,
        )

    padded_array = np.full(
        (preprocess_config.target_height, padded_width),
        preprocess_config.pad_pixel_value,
        dtype=np.float32,
    )
    # (target_height, padded_width)
    resized_pixels = np.asarray(resized_image, dtype=np.float32)
    # (target_height, scaled_width)
    padded_array[:, :scaled_width] = resized_pixels

    # Scale [0, 255] -> [-1.0, 1.0] so black ink is -1.0 and white paper/padding is +1.0 (D-48).
    scaled_array = (padded_array / 127.5) - 1.0
    # (target_height, padded_width)
    line_tensor = torch.from_numpy(scaled_array).unsqueeze(0)
    # (1, target_height, padded_width)
    return line_tensor


def count_ctc_required_steps(label_ids: Sequence[int]) -> int:
    """Return minimum CTC output time steps needed to emit ``label_ids``.

    CTC requires one extra ``<blank>`` step between every pair of consecutive
    identical token IDs (D-47).

    Args:
        label_ids: Encoded target token sequence (without blanks).

    Returns:
        Minimum number of encoder time steps required by ``CTCLoss``.
    """
    if not label_ids:
        return 0
    adjacent_repeats = sum(
        1
        for token_index in range(1, len(label_ids))
        if label_ids[token_index] == label_ids[token_index - 1]
    )
    return len(label_ids) + adjacent_repeats


def is_ctc_feasible(
    padded_width: int,
    label_ids: Sequence[int],
    downsample_factor: int = DEFAULT_DOWNSAMPLE_FACTOR,
) -> bool:
    """Return True when encoder time steps suffice for CTC alignment on ``label_ids``.

    Args:
        padded_width: Width in pixels of the preprocessed image tensor.
        label_ids: Encoded target token sequence.
        downsample_factor: Horizontal stride factor of the CNN encoder (default 4).

    Returns:
        True when ``padded_width // downsample_factor >= count_ctc_required_steps(label_ids)``.

    Raises:
        ValueError: If ``padded_width < 1`` or ``downsample_factor < 1``.
    """
    if padded_width < 1 or downsample_factor < 1:
        raise ValueError(
            f"padded_width and downsample_factor must be >= 1, "
            f"got ({padded_width}, {downsample_factor})"
        )

    output_time_steps = padded_width // downsample_factor
    return output_time_steps >= count_ctc_required_steps(label_ids)
