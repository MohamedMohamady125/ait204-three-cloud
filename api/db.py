"""Supabase persistence layer for the FastAPI tier.

All reads and writes the model service performs go through this module.
The service uses the service-role key, so it bypasses RLS; the Streamlit
tier never imports this module (it only holds the read-only anon key).
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Any, Optional

from supabase import Client, create_client

SUPABASE_URL_ENV = "SUPABASE_URL"
SUPABASE_KEY_ENV = "SUPABASE_SERVICE_ROLE_KEY"


@lru_cache(maxsize=1)
def get_client() -> Client:
    url = os.environ.get(SUPABASE_URL_ENV)
    key = os.environ.get(SUPABASE_KEY_ENV)
    if not url or not key:
        raise RuntimeError(
            f"{SUPABASE_URL_ENV} and {SUPABASE_KEY_ENV} must be set"
        )
    return create_client(url, key)


def project_ref() -> str:
    """Derive the Supabase project ref from the URL (first host label)."""
    url = os.environ.get(SUPABASE_URL_ENV, "")
    host = url.split("//")[-1]
    return host.split(".")[0] if host else "unknown"


def _clean(value: Optional[float]) -> Optional[float]:
    """JSON cannot carry NaN/inf; store them as null."""
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def ping() -> bool:
    try:
        get_client().table("datasets").select("id").limit(1).execute()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- datasets

def insert_dataset(
    name: str,
    slope: float,
    intercept: float,
    noise: float,
    n_points: int,
    seed: int,
) -> dict[str, Any]:
    row = {
        "name": name,
        "slope": slope,
        "intercept": intercept,
        "noise": noise,
        "n_points": n_points,
        "seed": seed,
    }
    res = get_client().table("datasets").insert(row).execute()
    return res.data[0]


def get_dataset(dataset_id: str) -> Optional[dict[str, Any]]:
    res = (
        get_client()
        .table("datasets")
        .select("*")
        .eq("id", dataset_id)
        .limit(1)
        .execute()
    )
    return res.data[0] if res.data else None


def list_datasets(limit: int = 50) -> list[dict[str, Any]]:
    res = (
        get_client()
        .table("datasets")
        .select("*")
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return res.data


# -------------------------------------------------------------------- runs

def insert_run(dataset_id: str, lr: float, batch_size: int, epochs: int) -> dict[str, Any]:
    row = {
        "dataset_id": dataset_id,
        "lr": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "status": "running",
    }
    res = get_client().table("runs").insert(row).execute()
    return res.data[0]


def update_run_telemetry(run_id: str, loss_history: list[Optional[float]]) -> None:
    get_client().table("runs").update(
        {"loss_history": [_clean(v) for v in loss_history]}
    ).eq("id", run_id).execute()


def finalize_run(
    run_id: str,
    status: str,
    mse: Optional[float],
    mae: Optional[float],
    r2: Optional[float],
    weights: dict[str, Optional[float]],
    loss_history: list[Optional[float]],
) -> dict[str, Any]:
    patch = {
        "status": status,
        "mse": _clean(mse),
        "mae": _clean(mae),
        "r2": _clean(r2),
        "weights_json": {k: _clean(v) for k, v in weights.items()},
        "loss_history": [_clean(v) for v in loss_history],
    }
    res = get_client().table("runs").update(patch).eq("id", run_id).execute()
    return res.data[0]


def get_run(run_id: str) -> Optional[dict[str, Any]]:
    res = (
        get_client()
        .table("runs")
        .select("*")
        .eq("id", run_id)
        .limit(1)
        .execute()
    )
    return res.data[0] if res.data else None


def list_runs(limit: int = 50) -> list[dict[str, Any]]:
    res = (
        get_client()
        .table("runs")
        .select("*")
        .order("created_at", desc=True)
        .limit(limit)
        .execute()
    )
    return res.data


# -------------------------------------------------------------- predictions

def insert_predictions(run_id: str, xs: list[float], yhats: list[float]) -> None:
    rows = [
        {"run_id": run_id, "x": float(x), "yhat": float(y)}
        for x, y in zip(xs, yhats)
    ]
    get_client().table("predictions").insert(rows).execute()
