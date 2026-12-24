"""Deterministic synthetic Urdu line image renderer using Pillow and libraqm.

Concept: synthetic-line-rendering. Requirements: FR-03. Tests: TC-04, TC-05, TC-06.
Decisions: D-42, D-43.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

from harf.data.normalisation import normalise_urdu_text


@dataclass(frozen=True)
class RenderConfig:
    """Sampling ranges for synthetic Urdu text-line rendering.

    Attributes:
        min_font_size: Minimum font size in points.
        max_font_size: Maximum font size in points.
        stroke_widths: Allowed PIL text stroke widths sampled per line.
        min_padding_x: Minimum horizontal margin in pixels on each side.
        max_padding_x: Maximum horizontal margin in pixels on each side.
        min_padding_y: Minimum vertical margin in pixels on top and bottom.
        max_padding_y: Maximum vertical margin in pixels on top and bottom.
        min_paper_level: Minimum background grayscale intensity (0..255).
        max_paper_level: Maximum background grayscale intensity (0..255).
        min_ink_level: Minimum foreground ink grayscale intensity (0..255).
        max_ink_level: Maximum foreground ink grayscale intensity (0..255).
        max_blur_radius: Maximum Gaussian blur radius in pixels.
        max_noise_std: Maximum Gaussian pixel noise standard deviation.
    """

    min_font_size: int = 28
    max_font_size: int = 44
    stroke_widths: tuple[int, ...] = (0, 0, 0, 1)
    min_padding_x: int = 12
    max_padding_x: int = 28
    min_padding_y: int = 8
    max_padding_y: int = 20
    min_paper_level: int = 225
    max_paper_level: int = 255
    min_ink_level: int = 0
    max_ink_level: int = 55
    max_blur_radius: float = 0.6
    max_noise_std: float = 6.0


def is_raqm_available() -> bool:
    """Return True if Pillow was built with libraqm/HarfBuzz/FriBidi shaping."""
    return bool(features.check("raqm"))


def require_raqm() -> None:
    """Raise ``RuntimeError`` when Pillow lacks ``raqm`` OpenType shaping support."""
    if not is_raqm_available():
        raise RuntimeError(
            "Pillow libraqm/HarfBuzz/FriBidi shaping support is required for Urdu "
            "Nastaliq rendering (D-42)."
        )


def _derive_render_seed(text: str, font_path: Path, seed: int) -> int:
    """Derive a stable 64-bit integer seed from ``(text, font_path.name, seed)``."""
    seed_payload = f"{text}\0{font_path.name}\0{seed}".encode()
    digest = hashlib.sha256(seed_payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


# CONCEPT: synthetic-line-rendering
def render_line(
    text: str,
    font_path: Path,
    seed: int = 0,
    config: RenderConfig | None = None,
    *,
    normalise: bool = True,
) -> Image.Image:
    """Render one synthetic Urdu text line deterministically as a grayscale image.

    Uses Pillow's ``raqm`` layout engine with ``direction="rtl"`` and
    ``language="ur"`` so Nastaliq contextual ligatures and diacritics shape
    properly (D-42, D-43). All random style parameters are derived strictly from
    ``(text, font_path.name, seed)``.

    Args:
        text: Urdu text string to render.
        font_path: Path to a ``.ttf`` or ``.otf`` font file.
        seed: Caller-supplied integer seed for style variation.
        config: Optional ``RenderConfig`` specifying sampling ranges.
        normalise: If True, runs ``normalise_urdu_text`` before shaping.

    Returns:
        Grayscale (``"L"``) PIL image at natural height with dark ink on light
        background.

    Raises:
        RuntimeError: If Pillow lacks ``raqm`` shaping support.
        FileNotFoundError: If ``font_path`` does not exist.
        ValueError: If ``text`` is empty after normalisation.
    """
    require_raqm()
    if not font_path.exists():
        raise FileNotFoundError(f"Font file not found: {font_path}")

    rendered_text = normalise_urdu_text(text) if normalise else text
    if not rendered_text:
        raise ValueError("Cannot render an empty text string")

    render_config = config or RenderConfig()
    derived_seed = _derive_render_seed(rendered_text, font_path, seed)
    style_rng = random.Random(derived_seed)
    pixel_rng = np.random.default_rng(derived_seed)

    font_size = style_rng.randint(render_config.min_font_size, render_config.max_font_size)
    stroke_width = style_rng.choice(render_config.stroke_widths)
    padding_left = style_rng.randint(render_config.min_padding_x, render_config.max_padding_x)
    padding_right = style_rng.randint(render_config.min_padding_x, render_config.max_padding_x)
    padding_top = style_rng.randint(render_config.min_padding_y, render_config.max_padding_y)
    padding_bottom = style_rng.randint(render_config.min_padding_y, render_config.max_padding_y)
    paper_level = style_rng.randint(
        render_config.min_paper_level, render_config.max_paper_level
    )
    ink_level = style_rng.randint(render_config.min_ink_level, render_config.max_ink_level)

    font = ImageFont.truetype(
        str(font_path),
        size=font_size,
        layout_engine=ImageFont.Layout.RAQM,
    )

    # Measure full glyph bounds first because Nastaliq descenders and overhangs
    # often extend past (0, 0); shifting by (-left, -top) prevents clipping.
    probe_image = Image.new("L", (1, 1), color=paper_level)
    probe_draw = ImageDraw.Draw(probe_image)
    left, top, right, bottom = probe_draw.textbbox(
        (0, 0),
        rendered_text,
        font=font,
        stroke_width=stroke_width,
        direction="rtl",
        language="ur",
    )

    text_width = max(1, right - left)
    text_height = max(1, bottom - top)
    canvas_width = text_width + padding_left + padding_right
    canvas_height = text_height + padding_top + padding_bottom

    line_image = Image.new("L", (canvas_width, canvas_height), color=paper_level)
    draw = ImageDraw.Draw(line_image)
    draw.text(
        (padding_left - left, padding_top - top),
        rendered_text,
        fill=ink_level,
        font=font,
        stroke_width=stroke_width,
        direction="rtl",
        language="ur",
    )

    if render_config.max_blur_radius > 0.0:
        blur_radius = style_rng.uniform(0.0, render_config.max_blur_radius)
        if blur_radius >= 0.15:
            line_image = line_image.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    if render_config.max_noise_std > 0.0:
        noise_std = style_rng.uniform(0.0, render_config.max_noise_std)
        if noise_std > 0.0:
            pixel_array = np.asarray(line_image, dtype=np.float32)  # (height, width)
            gaussian_noise = pixel_rng.normal(0.0, noise_std, size=pixel_array.shape)
            # (height, width)
            noisy_pixels = np.clip(pixel_array + gaussian_noise, 0.0, 255.0).astype(np.uint8)
            line_image = Image.fromarray(noisy_pixels, mode="L")

    return line_image
