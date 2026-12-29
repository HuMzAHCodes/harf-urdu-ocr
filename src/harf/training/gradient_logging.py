# CONCEPT: residual-connections
"""Per-layer gradient L2 norm extraction and vanishing-gradient diagnostics.

Concept: residual-connections. Requirements: FR-10. Tests: TC-18, TC-20.
Decisions: D-71 to D-73.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class GradientFlowSummary:
    """Structured snapshot of backward gradient norms across a model (FR-10, TC-18).

    Attributes:
        total_norm: Global L2 norm computed over all active gradient tensors.
        layer_norms: Mapping from parameter name to its L2 gradient norm.
        group_norms: Insertion-ordered mapping from module group to aggregated L2 norm.
        min_layer_norm: Smallest non-empty layer gradient norm observed.
        max_layer_norm: Largest layer gradient norm observed.
        non_finite_parameters: Tuple of parameter names whose gradients contain NaN/Inf.
        is_finite: ``True`` when ``non_finite_parameters`` is empty.
        first_to_last_ratio: Ratio ``first_group_norm / last_group_norm`` measuring how
            strongly gradients survive back to the earliest stage, or ``None``.
    """

    total_norm: float
    layer_norms: dict[str, float]
    group_norms: dict[str, float]
    min_layer_norm: float
    max_layer_norm: float
    non_finite_parameters: tuple[str, ...]
    is_finite: bool
    first_to_last_ratio: float | None


def compute_layer_gradient_norms(
    model: nn.Module,
    *,
    weight_only: bool = False,
) -> dict[str, float]:
    """Return per-parameter L2 gradient norms for every parameter with ``.grad`` (TC-18).

    Args:
        model: PyTorch module after ``loss.backward()``.
        weight_only: If ``True``, restricts tracking to ``.weight`` tensors with
            ``ndim >= 2`` (useful to isolate conv/linear matrices from BN biases).

    Returns:
        Insertion-ordered ``{parameter_name: grad_l2_norm}`` mapping.
    """
    layer_norms: dict[str, float] = {}
    for parameter_name, parameter in model.named_parameters():
        if not parameter.requires_grad or parameter.grad is None:
            continue
        if weight_only and (parameter.ndim < 2 or not parameter_name.endswith(".weight")):
            continue
        grad_norm = float(parameter.grad.detach().float().norm(2))
        layer_norms[parameter_name] = grad_norm
    return layer_norms


def find_non_finite_gradients(model: nn.Module) -> tuple[str, ...]:
    """Return names of any trainable parameters whose gradient has NaN or Inf values."""
    bad_parameters: list[str] = []
    for parameter_name, parameter in model.named_parameters():
        if parameter.requires_grad and parameter.grad is not None:
            if not bool(torch.isfinite(parameter.grad.detach()).all()):
                bad_parameters.append(parameter_name)
    return tuple(bad_parameters)


def default_group_name(parameter_name: str, depth: int = 2) -> str:
    """Derive a readable stage/module group name from a dotted parameter name."""
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    parts = parameter_name.split(".")
    if len(parts) <= 1:
        return parameter_name
    trimmed = parts[:-1]
    return ".".join(trimmed[:depth])


def summarize_gradient_flow(
    model: nn.Module,
    *,
    group_prefix_depth: int = 2,
    group_fn: Callable[[str], str] | None = None,
    weight_only: bool = False,
    fail_on_empty: bool = True,
    fail_on_non_finite: bool = False,
) -> GradientFlowSummary:
    """Compute global, grouped, and per-layer gradient norms after backward (FR-10, TC-18).

    Args:
        model: Model on which ``loss.backward()`` has just run.
        group_prefix_depth: Dotted module prefix segments kept by ``default_group_name``.
        group_fn: Optional custom callable mapping ``parameter_name -> group_label``.
        weight_only: If ``True``, include only >=2D ``.weight`` parameter matrices.
        fail_on_empty: Raise ``ValueError`` if zero gradients are populated.
        fail_on_non_finite: Raise ``ValueError`` if any gradient is NaN or Inf.

    Returns:
        ``GradientFlowSummary`` containing norms, finiteness, and first/last ratio.

    Raises:
        ValueError: When requested checks fail on empty or non-finite gradients.
    """
    layer_norms = compute_layer_gradient_norms(model, weight_only=weight_only)
    if fail_on_empty and not layer_norms:
        raise ValueError("No populated parameter gradients found; run loss.backward() first")

    non_finite = find_non_finite_gradients(model)
    if fail_on_non_finite and non_finite:
        raise ValueError(f"Non-finite gradients detected in: {list(non_finite)}")

    grouped_squared_sums: dict[str, float] = defaultdict(float)
    resolve_group = (
        group_fn
        if group_fn is not None
        else lambda name: default_group_name(name, depth=group_prefix_depth)
    )
    total_squared_sum = 0.0
    for parameter_name, norm_value in layer_norms.items():
        squared = norm_value * norm_value
        total_squared_sum += squared
        grouped_squared_sums[resolve_group(parameter_name)] += squared

    group_norms = {
        group_name: math.sqrt(squared_sum)
        for group_name, squared_sum in grouped_squared_sums.items()
    }
    group_values = list(group_norms.values())
    first_to_last_ratio: float | None = None
    if len(group_values) >= 2 and group_values[-1] > 0.0:
        first_to_last_ratio = group_values[0] / group_values[-1]

    norm_values = list(layer_norms.values())
    return GradientFlowSummary(
        total_norm=math.sqrt(total_squared_sum),
        layer_norms=layer_norms,
        group_norms=group_norms,
        min_layer_norm=min(norm_values) if norm_values else 0.0,
        max_layer_norm=max(norm_values) if norm_values else 0.0,
        non_finite_parameters=non_finite,
        is_finite=len(non_finite) == 0,
        first_to_last_ratio=first_to_last_ratio,
    )


def compare_autopsy_ratios(
    plain_group_norms: Mapping[str, float],
    residual_group_norms: Mapping[str, float],
    *,
    early_group: str,
    late_group: str,
) -> dict[str, float]:
    """Compare early-to-late gradient survival between plain and residual models (TC-20).

    Args:
        plain_group_norms: Grouped gradient norms with skip connections disabled.
        residual_group_norms: Grouped gradient norms with skip connections enabled.
        early_group: Group key near layer 1 / input stem.
        late_group: Group key near the final encoder stage.

    Returns:
        Dictionary with ``plain_ratio``, ``residual_ratio``, and
        ``early_preservation_gain``.

    Raises:
        KeyError: If either ``early_group`` or ``late_group`` is missing.
        ValueError: If either ``late_group`` norm is zero.
    """
    plain_early = float(plain_group_norms[early_group])
    plain_late = float(plain_group_norms[late_group])
    residual_early = float(residual_group_norms[early_group])
    residual_late = float(residual_group_norms[late_group])

    if plain_late <= 0.0 or residual_late <= 0.0:
        raise ValueError(
            f"Late-group gradient norms must be > 0 (plain={plain_late}, res={residual_late})"
        )

    plain_ratio = plain_early / plain_late
    residual_ratio = residual_early / residual_late
    gain = residual_ratio / plain_ratio if plain_ratio > 0.0 else float("inf")
    return {
        "plain_early_norm": plain_early,
        "plain_late_norm": plain_late,
        "plain_ratio": plain_ratio,
        "residual_early_norm": residual_early,
        "residual_late_norm": residual_late,
        "residual_ratio": residual_ratio,
        "early_preservation_gain": gain,
    }
