# CONCEPT: training-loop
"""Typed YAML experiment configuration and environment-variable expansion.

Concept: training-loop. Requirements: FR-09. Tests: TC-17.
Decisions: D-53, D-61, D-67, D-70.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from harf.data.bucketing import DEFAULT_WIDTH_BUCKETS
from harf.data.preprocessing import DEFAULT_MAX_WIDTH, DEFAULT_TARGET_HEIGHT
from harf.models.cnn_encoder import DEFAULT_ENCODER_CHANNELS, DEFAULT_POOL_KERNELS
from harf.training.seed import DEFAULT_SEED

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


def expand_env_placeholders(raw_value: Any, environ: Mapping[str, str] | None = None) -> Any:
    """Recursively expand ``${VAR:-default}`` placeholders inside loaded YAML values.

    Args:
        raw_value: Parsed YAML scalar, sequence, or mapping.
        environ: Optional environment mapping; defaults to ``os.environ``.

    Returns:
        Copy of ``raw_value`` with string placeholders substituted.

    Raises:
        ValueError: If a referenced variable has neither a value nor a default.
    """
    env_lookup = os.environ if environ is None else environ
    if isinstance(raw_value, dict):
        return {
            key: expand_env_placeholders(value, env_lookup)
            for key, value in raw_value.items()
        }
    if isinstance(raw_value, list):
        return [expand_env_placeholders(item, env_lookup) for item in raw_value]
    if not isinstance(raw_value, str):
        return raw_value

    def _replace(match: re.Match[str]) -> str:
        variable_name = match.group(1)
        default_value = match.group(2)
        env_value = env_lookup.get(variable_name, "")
        if env_value:
            return env_value
        if default_value is not None:
            return default_value
        raise ValueError(
            f"Missing required environment variable '{variable_name}' with no default"
        )

    return _ENV_PATTERN.sub(_replace, raw_value)


def resolve_device(device_spec: str) -> torch.device:
    """Resolve ``'auto'``, ``'cpu'``, or ``'cuda...'`` into a validated ``torch.device``.

    Raises:
        ValueError: If CUDA is requested explicitly when unavailable or device is invalid.
    """
    normalised = device_spec.strip().lower()
    if normalised == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalised == "cpu":
        return torch.device("cpu")
    if normalised.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ValueError(f"Requested CUDA device {device_spec!r}, but CUDA is unavailable")
        return torch.device(normalised)
    raise ValueError(f"Unsupported device specification: {device_spec!r}")


class DataConfig(BaseModel):
    """Dataset, manifest, vocabulary, and width-bucketing configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    data_root: Path
    train_manifests: tuple[Path, ...] = Field(min_length=1)
    eval_manifests: dict[str, Path] = Field(min_length=1)
    primary_eval_split: str = Field(min_length=1)
    vocab_path: Path | None = None
    vocab_min_frequency: int = Field(default=20, ge=1)
    target_height: int = Field(default=DEFAULT_TARGET_HEIGHT, ge=1)
    max_width: int = Field(default=DEFAULT_MAX_WIDTH, ge=4)
    batch_size: int = Field(default=32, ge=1)
    num_workers: int = Field(default=2, ge=0)
    bucket_boundaries: tuple[int, ...] = DEFAULT_WIDTH_BUCKETS

    @model_validator(mode="after")
    def _validate_eval_split(self) -> DataConfig:
        """Ensure ``primary_eval_split`` exists in ``eval_manifests``."""
        if self.primary_eval_split not in self.eval_manifests:
            raise ValueError(
                f"primary_eval_split={self.primary_eval_split!r} must be one of "
                f"{sorted(self.eval_manifests)}"
            )
        return self


class ModelConfig(BaseModel):
    """Convolutional line encoder architecture configuration (D-61)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage_channels: tuple[int, ...] = DEFAULT_ENCODER_CHANNELS
    pool_kernels: tuple[tuple[int, int], ...] = DEFAULT_POOL_KERNELS

    @model_validator(mode="after")
    def _validate_stages(self) -> ModelConfig:
        """Ensure stage channel counts and pooling kernels align."""
        if not self.stage_channels or len(self.stage_channels) != len(self.pool_kernels):
            raise ValueError("stage_channels and pool_kernels must be non-empty and equal length")
        return self


class TrainingConfig(BaseModel):
    """Optimisation, mixed-precision, and gradient-clipping hyperparameters (D-69, D-70)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    num_epochs: int = Field(default=15, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    max_grad_norm: float = Field(default=5.0, gt=0.0)
    use_amp: bool = True
    device: str = "auto"


class OutputConfig(BaseModel):
    """Checkpoint, JSONL history, and Drive TensorBoard output paths (D-67, D-68)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    checkpoint_dir: Path
    metrics_dir: Path
    tensorboard_dir: Path | None = None


class ExperimentConfig(BaseModel):
    """Top-level typed experiment configuration read from YAML (D-70)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_name: str = Field(min_length=1)
    seed: int = Field(default=DEFAULT_SEED, ge=0)
    deterministic: bool = False
    data: DataConfig
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    output: OutputConfig


def _deep_merge(base: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge nested dictionaries for config overrides."""
    merged = dict(base)
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_experiment_config(
    config_path: Path,
    *,
    overrides: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> ExperimentConfig:
    """Load, expand environment placeholders, apply overrides, and validate YAML config.

    Args:
        config_path: Path to a YAML experiment configuration file.
        overrides: Optional nested mapping overriding keys loaded from YAML.
        environ: Optional environment variable mapping for ``${VAR:-default}``.

    Returns:
        Validated immutable ``ExperimentConfig`` instance.

    Raises:
        FileNotFoundError: If ``config_path`` does not exist.
        ValueError: If YAML is not a mapping or fails schema validation.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if not isinstance(loaded, dict):
        raise ValueError(f"Config file {config_path} must define a YAML mapping")

    expanded = expand_env_placeholders(loaded, environ=environ)
    if overrides:
        expanded = _deep_merge(expanded, overrides)

    return ExperimentConfig.model_validate(expanded)


def dump_config_dict(config: ExperimentConfig) -> dict[str, Any]:
    """Serialise ``config`` into JSON-safe built-ins for checkpoints and logs."""
    return config.model_dump(mode="json")
