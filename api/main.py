"""FastAPI model service for the three-cloud linear regression demo.

Streamlit (Streamlit Community Cloud) calls this service over HTTPS for
every training job and prediction. This service reads datasets from
Supabase before training and writes run records back after training.
No model code runs in the Streamlit process.
"""

from __future__ import annotations

import os
import subprocess

import torch
from fastapi import FastAPI, HTTPException

from api import db
from api.training import predict as apply_weights
from api.training import train_linear_regression
from shared.schemas import (
    DatasetCreateRequest,
    DatasetResponse,
    HealthResponse,
    Metrics,
    PredictRequest,
    PredictResponse,
    RunResponse,
    TrainRequest,
    TrainResponse,
    VersionResponse,
)

app = FastAPI(
    title="Three-Cloud Linear Regression API",
    description="Model tier: trains and serves a PyTorch linear regression "
    "backed by Supabase Postgres.",
    version="1.0.0",
)


def _git_sha() -> str:
    # Render exposes the deployed commit; GIT_SHA covers other hosts;
    # local git covers dev.
    sha = os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_SHA")
    if sha:
        return sha
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


@app.post("/datasets", response_model=DatasetResponse, status_code=201)
def create_dataset(req: DatasetCreateRequest) -> DatasetResponse:
    row = db.insert_dataset(
        name=req.name,
        slope=req.slope,
        intercept=req.intercept,
        noise=req.noise,
        n_points=req.n_points,
        seed=req.seed,
    )
    return DatasetResponse(**row)


@app.get("/datasets", response_model=list[DatasetResponse])
def get_datasets() -> list[DatasetResponse]:
    return [DatasetResponse(**r) for r in db.list_datasets()]


@app.post("/train", response_model=TrainResponse)
def train(req: TrainRequest) -> TrainResponse:
    dataset = db.get_dataset(req.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="dataset not found")

    run = db.insert_run(req.dataset_id, req.lr, req.batch_size, req.epochs)
    run_id = run["id"]

    def on_epoch(_epoch: int, loss_history: list) -> None:
        # Per-epoch loss telemetry: the UI polls GET /runs/{run_id},
        # which reads this column from Supabase.
        db.update_run_telemetry(run_id, loss_history)

    try:
        result = train_linear_regression(
            dataset_row=dataset,
            lr=req.lr,
            batch_size=req.batch_size,
            epochs=req.epochs,
            on_epoch=on_epoch,
        )
    except Exception as exc:  # record the failure before surfacing it
        db.finalize_run(run_id, "failed", None, None, None, {}, [])
        raise HTTPException(status_code=500, detail=f"training failed: {exc}")

    db.finalize_run(
        run_id,
        result.status,
        result.mse,
        result.mae,
        result.r2,
        result.weights,
        result.loss_history,
    )
    return TrainResponse(
        run_id=run_id,
        status=result.status,
        metrics=Metrics(mse=result.mse, mae=result.mae, r2=result.r2),
        weights=result.weights,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    run = db.get_run(req.run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    weights = run.get("weights_json") or {}
    weight, bias = weights.get("weight"), weights.get("bias")
    if weight is None or bias is None:
        raise HTTPException(
            status_code=409,
            detail="run has no usable weights (still running or diverged)",
        )
    yhat = apply_weights(weight, bias, req.x)
    db.insert_predictions(req.run_id, req.x, yhat)
    return PredictResponse(run_id=req.run_id, x=req.x, yhat=yhat)


@app.get("/runs", response_model=list[RunResponse])
def runs() -> list[RunResponse]:
    return [RunResponse(**r) for r in db.list_runs(limit=50)]


@app.get("/runs/{run_id}", response_model=RunResponse)
def run_detail(run_id: str) -> RunResponse:
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    return RunResponse(**run)


@app.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    try:
        torch.nn.Linear(1, 1)
        model_ok = True
    except Exception:
        model_ok = False
    supabase_ok = db.ping()
    if not (model_ok and supabase_ok):
        raise HTTPException(
            status_code=503,
            detail={"model_loader": model_ok, "supabase": supabase_ok},
        )
    return HealthResponse(status="ok", model_loader=model_ok, supabase=supabase_ok)


@app.get("/version", response_model=VersionResponse)
def version() -> VersionResponse:
    return VersionResponse(
        git_sha=_git_sha(),
        pytorch_version=torch.__version__,
        supabase_project_ref=db.project_ref(),
    )
