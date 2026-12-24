"""Visual QA grid builder for comparing synthetic renders and real line scans.

Concept: synthetic-line-rendering. Requirements: FR-03.
Decisions: D-42, D-43.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from harf.data.renderer import RenderConfig, render_line


def _pad_row_image(
    row_image: Image.Image,
    label_text: str,
    target_width: int,
    label_column_width: int,
    row_padding: int,
) -> Image.Image:
    """Place one grayscale line image beside a text label inside a full-width strip."""
    row_height = max(row_image.height + 2 * row_padding, 36)
    strip_image = Image.new("L", (target_width, row_height), color=255)
    draw = ImageDraw.Draw(strip_image)
    default_font = ImageFont.load_default()

    draw.text((10, row_height // 2 - 6), label_text[:30], fill=40, font=default_font)
    strip_image.paste(row_image, (label_column_width, row_padding))
    draw.line([(0, row_height - 1), (target_width, row_height - 1)], fill=200, width=1)
    return strip_image


# CONCEPT: synthetic-line-rendering
def build_qa_grid(
    texts: Sequence[str],
    font_paths: Sequence[Path],
    *,
    real_image_paths: Sequence[Path] = (),
    seed: int = 0,
    config: RenderConfig | None = None,
    label_column_width: int = 240,
    row_padding: int = 10,
) -> Image.Image:
    """Build a vertical contact sheet comparing rendered lines and optional real scans.

    Args:
        texts: Urdu text strings to render with each font.
        font_paths: Font files (``.ttf`` or ``.otf``) to evaluate.
        real_image_paths: Optional paths to real dataset line images placed at
            the top of the contact sheet for visual side-by-side comparison.
        seed: Base random seed passed to ``render_line``.
        config: Optional ``RenderConfig`` overrides.
        label_column_width: Width in pixels reserved on the left for row captions.
        row_padding: Vertical padding above and below each line image.

    Returns:
        Combined grayscale (``"L"``) PIL contact-sheet image.

    Raises:
        ValueError: If neither ``real_image_paths`` nor ``(texts, font_paths)``
            produces any rows.
    """
    labelled_rows: list[tuple[str, Image.Image]] = []

    for real_index, image_path in enumerate(real_image_paths):
        real_image = Image.open(image_path).convert("L")
        labelled_rows.append((f"real[{real_index}]: {image_path.name}", real_image))

    for font_index, font_path in enumerate(font_paths):
        for text_index, line_text in enumerate(texts):
            line_seed = seed + font_index * 1000 + text_index
            rendered_image = render_line(
                line_text,
                font_path,
                seed=line_seed,
                config=config,
            )
            labelled_rows.append((f"{font_path.stem} #{text_index}", rendered_image))

    if not labelled_rows:
        raise ValueError("Cannot build an empty QA grid: provide texts+fonts or real images")

    max_image_width = max(row_image.width for _, row_image in labelled_rows)
    canvas_width = label_column_width + max_image_width + 20

    row_strips = [
        _pad_row_image(
            row_image,
            row_label,
            target_width=canvas_width,
            label_column_width=label_column_width,
            row_padding=row_padding,
        )
        for row_label, row_image in labelled_rows
    ]

    total_height = sum(strip.height for strip in row_strips)
    grid_image = Image.new("L", (canvas_width, total_height), color=255)
    vertical_cursor = 0
    for strip in row_strips:
        grid_image.paste(strip, (0, vertical_cursor))
        vertical_cursor += strip.height

    return grid_image


def save_qa_grid(
    output_path: Path,
    texts: Sequence[str],
    font_paths: Sequence[Path],
    *,
    real_image_paths: Sequence[Path] = (),
    seed: int = 0,
    config: RenderConfig | None = None,
) -> Path:
    """Render and save a visual QA contact sheet PNG to ``output_path``.

    Args:
        output_path: Destination PNG file path (parent directories created).
        texts: Urdu text strings to render.
        font_paths: Font paths to render with.
        real_image_paths: Optional real scan images to include at the top.
        seed: Base random seed.
        config: Optional ``RenderConfig`` overrides.

    Returns:
        The ``output_path`` where the PNG was saved.
    """
    grid_image = build_qa_grid(
        texts=texts,
        font_paths=font_paths,
        real_image_paths=real_image_paths,
        seed=seed,
        config=config,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid_image.save(output_path)
    return output_path
