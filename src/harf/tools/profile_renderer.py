"""Throughput profiler for synthetic Urdu line rendering.

Concept: synthetic-line-rendering. Requirements: NFR-10. Tests: TC-16.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from harf.data.renderer import RenderConfig, render_line


@dataclass(frozen=True)
class ThroughputProfile:
    """Measured rendering speed for one font over a sample of Urdu text lines.

    Attributes:
        line_count: Number of rendered lines timed.
        elapsed_seconds: Total wall-clock seconds elapsed.
        lines_per_second: Single-worker rendering rate (lines/s).
        milliseconds_per_line: Average render latency per line (ms).
        font_name: Filename of the font profiled.
    """

    line_count: int
    elapsed_seconds: float
    lines_per_second: float
    milliseconds_per_line: float
    font_name: str


# CONCEPT: synthetic-line-rendering
def profile_renderer(
    texts: Sequence[str],
    font_path: Path,
    *,
    num_lines: int = 200,
    seed: int = 0,
    config: RenderConfig | None = None,
) -> ThroughputProfile:
    """Benchmark single-worker synthetic rendering speed on ``texts`` (TC-16).

    Args:
        texts: Non-empty sequence of Urdu lines to cycle through.
        font_path: Path to the ``.ttf`` or ``.otf`` font being profiled.
        num_lines: Total lines to render during the timed benchmark.
        seed: Base random seed incremented per rendered line.
        config: Optional ``RenderConfig`` overrides.

    Returns:
        ``ThroughputProfile`` with elapsed time and lines/second rate.

    Raises:
        ValueError: If ``texts`` is empty or ``num_lines < 1``.
    """
    if not texts:
        raise ValueError("texts must contain at least one line to profile")
    if num_lines < 1:
        raise ValueError(f"num_lines must be >= 1, got {num_lines}")

    # Warm up font loading once before starting the stopwatch.
    render_line(texts[0], font_path, seed=seed, config=config)

    text_count = len(texts)
    start_time = time.perf_counter()
    for line_index in range(num_lines):
        sample_text = texts[line_index % text_count]
        render_line(sample_text, font_path, seed=seed + line_index, config=config)
    elapsed_seconds = max(time.perf_counter() - start_time, 1e-9)

    return ThroughputProfile(
        line_count=num_lines,
        elapsed_seconds=elapsed_seconds,
        lines_per_second=num_lines / elapsed_seconds,
        milliseconds_per_line=(elapsed_seconds / num_lines) * 1000.0,
        font_name=font_path.name,
    )


def format_throughput_profile(profile: ThroughputProfile) -> str:
    """Format a ``ThroughputProfile`` as a one-line summary for logs and notebooks."""
    return (
        f"{profile.font_name}: {profile.line_count} lines in "
        f"{profile.elapsed_seconds:.2f}s -> {profile.lines_per_second:.1f} lines/s "
        f"({profile.milliseconds_per_line:.2f} ms/line)"
    )
