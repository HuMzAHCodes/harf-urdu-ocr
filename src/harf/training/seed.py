# CONCEPT: training-loop
"""Deterministic seeding and RNG state capture/restore utilities.

Concept: training-loop. Requirements: FR-09. Tests: TC-12.
Decisions: D-68.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import torch

DEFAULT_SEED = 42


def seed_everything(seed: int = DEFAULT_SEED, *, deterministic: bool = False) -> int:
    """Seed Python, NumPy, and PyTorch CPU/CUDA random number generators.

    Args:
        seed: Non-negative integer seed value.
        deterministic: If ``True``, sets ``cudnn.deterministic = True`` and disables
            ``cudnn.benchmark`` for repeatable CUDA convolutions.

    Returns:
        The applied seed integer.

    Raises:
        ValueError: If ``seed < 0``.
    """
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic

    return seed


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, and PyTorch CPU/CUDA RNG states for exact resume (D-68).

    Returns:
        Dictionary containing serialisable snapshots of each active RNG backend.
    """
    numpy_algo, numpy_keys, numpy_pos, numpy_has_gauss, numpy_cached = np.random.get_state()
    cuda_states: list[torch.Tensor] | None = (
        [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else None
    )
    return {
        "python": random.getstate(),
        "numpy": (
            str(numpy_algo),
            [int(value) for value in numpy_keys.tolist()],
            int(numpy_pos),
            int(numpy_has_gauss),
            float(numpy_cached),
        ),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": cuda_states,
    }


def restore_rng_state(rng_state: Mapping[str, Any]) -> None:
    """Restore Python, NumPy, and PyTorch CPU/CUDA RNG states from ``capture_rng_state``.

    Args:
        rng_state: Mapping previously returned by ``capture_rng_state()``.

    Raises:
        ValueError: If required RNG state keys are missing or malformed.
    """
    required_keys = ("python", "numpy", "torch_cpu")
    missing_keys = [key for key in required_keys if key not in rng_state]
    if missing_keys:
        raise ValueError(f"Missing required RNG state keys: {missing_keys}")

    random.setstate(rng_state["python"])

    numpy_algo, numpy_keys, numpy_pos, numpy_has_gauss, numpy_cached = rng_state["numpy"]
    np.random.set_state(
        (
            str(numpy_algo),
            np.asarray(numpy_keys, dtype=np.uint32),
            int(numpy_pos),
            int(numpy_has_gauss),
            float(numpy_cached),
        )
    )

    torch_cpu_state = rng_state["torch_cpu"]
    if not isinstance(torch_cpu_state, torch.Tensor):
        raise ValueError("rng_state['torch_cpu'] must be a torch.Tensor")
    torch.set_rng_state(torch_cpu_state.to(device="cpu", dtype=torch.uint8))

    cuda_states = rng_state.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        restorable_states = [
            state.to(device="cpu", dtype=torch.uint8)
            for state in cuda_states[:device_count]
        ]
        if len(restorable_states) == device_count:
            torch.cuda.set_rng_state_all(restorable_states)


def make_worker_init_fn(base_seed: int = DEFAULT_SEED) -> Callable[[int], None]:
    """Create a ``DataLoader`` ``worker_init_fn`` seeding each worker deterministically.

    Args:
        base_seed: Non-negative base seed offset by PyTorch's ``worker_id``.

    Returns:
        Callable matching ``torch.utils.data.DataLoader(..., worker_init_fn=...)``.

    Raises:
        ValueError: If ``base_seed < 0``.
    """
    if base_seed < 0:
        raise ValueError(f"base_seed must be >= 0, got {base_seed}")

    def _init_worker(worker_id: int) -> None:
        worker_seed = (base_seed + worker_id) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init_worker
