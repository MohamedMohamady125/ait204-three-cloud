"""Synthetic dataset generator.

Lives in shared/ so both the FastAPI tier and any offline tooling can import
it. A dataset row in Supabase stores only the generative parameters
(slope, intercept, noise, n_points, seed); this module turns those
parameters back into the exact same points deterministically.
"""

from __future__ import annotations

import numpy as np


def generate_points(
    slope: float,
    intercept: float,
    noise: float,
    n_points: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (x, y) from y = slope * x + intercept + N(0, noise).

    x is sampled uniformly on [-10, 10]. The RNG is fully seeded, so the
    same parameter row always reproduces the same dataset.
    """
    if n_points < 2:
        raise ValueError("n_points must be >= 2")
    if noise < 0:
        raise ValueError("noise must be >= 0")

    rng = np.random.default_rng(seed)
    x = rng.uniform(-10.0, 10.0, size=n_points)
    y = slope * x + intercept + rng.normal(0.0, noise, size=n_points)
    return x.astype(np.float64), y.astype(np.float64)


def train_test_split(
    x: np.ndarray,
    y: np.ndarray,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic shuffled split. Returns (x_train, y_train, x_test, y_test)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x))
    n_test = max(1, int(round(len(x) * test_fraction)))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return x[train_idx], y[train_idx], x[test_idx], y[test_idx]
