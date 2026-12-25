"""Tests for line image preprocessing and CTC feasibility checks.

Concept: line-image-preprocessing. Requirements: FR-04. Tests: TC-07.
"""

import pytest
import torch
from PIL import Image, ImageDraw

from harf.data.preprocessing import (
    PreprocessConfig,
    align_width,
    compute_scaled_width,
    count_ctc_required_steps,
    is_ctc_feasible,
    preprocess_line_image,
)


def test_preprocess_returns_grayscale_height_64_float32_from_rgb_and_rgba():
    """TC-07: any image mode converts to float32 tensor (1, 64, W_pad)."""
    rgb_image = Image.new("RGB", (120, 32), color=(255, 255, 255))
    rgba_image = Image.new("RGBA", (120, 32), color=(255, 255, 255, 255))

    rgb_tensor = preprocess_line_image(rgb_image)
    rgba_tensor = preprocess_line_image(rgba_image)

    assert rgb_tensor.dtype == torch.float32
    assert rgba_tensor.dtype == torch.float32
    assert tuple(rgb_tensor.shape) == (1, 64, 240)
    assert tuple(rgba_tensor.shape) == (1, 64, 240)


def test_preprocess_mirrors_right_side_ink_to_left_before_padding():
    """TC-07 (D-06, D-47): ink near the right edge flips to the left; right pad stays white."""
    raw_image = Image.new("L", (100, 32), color=255)
    draw = ImageDraw.Draw(raw_image)
    # Draw a dark ink block exclusively on the right side (x in [75..95]).
    draw.rectangle((75, 8, 95, 24), fill=0)

    scaled_width = compute_scaled_width(raw_image.width, raw_image.height)
    assert scaled_width == 200

    tensor = preprocess_line_image(raw_image, target_width=240)
    assert tuple(tensor.shape) == (1, 64, 240)

    # Mirrored ink must sit near the left half of the active line width, not on the right.
    left_quarter_min = float(tensor[0, :, :50].min())
    right_quarter_min = float(tensor[0, :, 150:200].min())
    right_pad_min = float(tensor[0, :, 200:].min())

    assert left_quarter_min < -0.5
    assert right_quarter_min == pytest.approx(1.0)
    assert right_pad_min == pytest.approx(1.0)


def test_preprocess_aligns_width_to_4_and_caps_at_1600():
    """TC-07 (D-49): unbucketed width aligns to multiple of 4 and caps at 1600."""
    # Width 50 x height 32 -> scaled_width = 100 (multiple of 4).
    assert align_width(101) == 104
    assert align_width(1600) == 1600

    odd_aspect_image = Image.new("L", (51, 32), color=255)
    odd_tensor = preprocess_line_image(odd_aspect_image)
    # 51 * (64 / 32) = 102 -> aligned up to 104.
    assert tuple(odd_tensor.shape) == (1, 64, 104)

    very_wide_image = Image.new("L", (4000, 64), color=255)
    capped_tensor = preprocess_line_image(very_wide_image)
    assert tuple(capped_tensor.shape) == (1, 64, 1600)


def test_pixel_scaling_and_white_padding_range():
    """D-48, D-49, D-50: black ink maps near -1.0 and white paper/pad maps to +1.0."""
    raw_image = Image.new("L", (40, 64), color=255)
    draw = ImageDraw.Draw(raw_image)
    draw.rectangle((10, 16, 25, 48), fill=0)

    tensor = preprocess_line_image(raw_image, target_width=80)
    assert float(tensor.min()) == pytest.approx(-1.0, abs=1e-5)
    assert float(tensor.max()) == pytest.approx(1.0, abs=1e-5)
    assert torch.all(tensor[0, :, 40:] == 1.0)


def test_ctc_feasibility_counts_adjacent_repeats_and_downsample():
    assert count_ctc_required_steps([]) == 0
    assert count_ctc_required_steps([5, 6, 7]) == 3
    # Two adjacent identical tokens require an extra CTC blank step.
    assert count_ctc_required_steps([5, 5, 7]) == 4
    assert count_ctc_required_steps([5, 5, 5]) == 5

    # Width 12 with downsample 4 yields 3 output time steps: fits [5, 6, 7], not [5, 5, 7].
    assert is_ctc_feasible(12, [5, 6, 7], downsample_factor=4) is True
    assert is_ctc_feasible(12, [5, 5, 7], downsample_factor=4) is False
    assert is_ctc_feasible(16, [5, 5, 7], downsample_factor=4) is True


def test_preprocessing_validation_errors():
    valid_image = Image.new("L", (50, 64), color=255)

    with pytest.raises(ValueError, match="target_width must be in"):
        preprocess_line_image(valid_image, target_width=40)
    with pytest.raises(ValueError, match="target_width must be in"):
        preprocess_line_image(valid_image, target_width=2000)

    with pytest.raises(ValueError, match="positive"):
        compute_scaled_width(0, 64)
    with pytest.raises(ValueError, match="Invalid width alignment"):
        align_width(1700, max_width=1600)
    with pytest.raises(ValueError, match="must be >= 1"):
        is_ctc_feasible(0, [5], downsample_factor=4)
    with pytest.raises(ValueError, match="pad_pixel_value"):
        PreprocessConfig(pad_pixel_value=300)
