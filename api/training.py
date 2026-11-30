"""PyTorch gradient-descent training loop for the linear regression demo.

The dataset is pulled from Supabase as a parameter row and regenerated
deterministically with shared.generator, trained with mini-batch SGD, and
the resulting run row (metrics, weights, per-epoch loss telemetry) is
written back to Supabase by the caller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from shared.generator import generate_points, train_test_split

TELEMETRY_EVERY = 10  # push loss history to Supabase every N epochs


@dataclass
class TrainResult:
    status: str                       # 'complete' or 'diverged'
    weight: Optional[float]
    bias: Optional[float]
    mse: Optional[float]
    mae: Optional[float]
    r2: Optional[float]
    loss_history: list[Optional[float]] = field(default_factory=list)

    @property
    def weights(self) -> dict[str, Optional[float]]:
        return {"weight": self.weight, "bias": self.bias}


def _finite(v: float) -> Optional[float]:
    return float(v) if math.isfinite(v) else None


def train_linear_regression(
    dataset_row: dict,
    lr: float,
    batch_size: int,
    epochs: int,
    on_epoch: Optional[Callable[[int, list[Optional[float]]], None]] = None,
) -> TrainResult:
    """Fit y = w*x + b with mini-batch SGD on the regenerated dataset.

    Metrics are computed on a held-out 20% test split, never on the
    training data. If the loss overflows (divergence, e.g. lr too high),
    training stops early and the run is marked 'diverged'.
    """
    torch.manual_seed(int(dataset_row.get("seed", 42)))

    x, y = generate_points(
        slope=float(dataset_row["slope"]),
        intercept=float(dataset_row["intercept"]),
        noise=float(dataset_row["noise"]),
        n_points=int(dataset_row["n_points"]),
        seed=int(dataset_row.get("seed", 42)),
    )
    x_train, y_train, x_test, y_test = train_test_split(
        x, y, test_fraction=0.2, seed=int(dataset_row.get("seed", 42))
    )

    xt = torch.tensor(x_train, dtype=torch.float32).unsqueeze(1)
    yt = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
    loader = DataLoader(
        TensorDataset(xt, yt), batch_size=batch_size, shuffle=True
    )

    model = torch.nn.Linear(1, 1)
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    loss_history: list[Optional[float]] = []
    diverged = False

    for epoch in range(epochs):
        epoch_loss, n_batches = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        mean_loss = epoch_loss / max(n_batches, 1)
        loss_history.append(_finite(mean_loss))

        if on_epoch is not None and (epoch % TELEMETRY_EVERY == 0 or epoch == epochs - 1):
            on_epoch(epoch, loss_history)

        if not math.isfinite(mean_loss) or mean_loss > 1e12:
            diverged = True
            break

    weight = model.weight.item()
    bias = model.bias.item()
    if not (math.isfinite(weight) and math.isfinite(bias)):
        diverged = True

    if diverged:
        return TrainResult(
            status="diverged",
            weight=_finite(weight),
            bias=_finite(bias),
            mse=None,
            mae=None,
            r2=None,
            loss_history=loss_history,
        )

    with torch.no_grad():
        xte = torch.tensor(x_test, dtype=torch.float32).unsqueeze(1)
        yhat = model(xte).squeeze(1).numpy().astype(np.float64)

    mse = float(np.mean((y_test - yhat) ** 2))
    mae = float(np.mean(np.abs(y_test - yhat)))
    ss_res = float(np.sum((y_test - yhat) ** 2))
    ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return TrainResult(
        status="complete",
        weight=weight,
        bias=bias,
        mse=mse,
        mae=mae,
        r2=r2,
        loss_history=loss_history,
    )


def predict(weight: float, bias: float, xs: list[float]) -> list[float]:
    """Apply fitted weights. Kept in the API tier; Streamlit never computes."""
    model = torch.nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(weight)
        model.bias.fill_(bias)
        xt = torch.tensor(xs, dtype=torch.float32).unsqueeze(1)
        return [float(v) for v in model(xt).squeeze(1)]
