"""Pydantic request/response models shared by the API and its tests."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class DatasetCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    slope: float
    intercept: float
    noise: float = Field(ge=0)
    n_points: int = Field(default=500, ge=2, le=100_000)
    seed: int = 42


class DatasetResponse(BaseModel):
    id: str
    name: str
    slope: float
    intercept: float
    noise: float
    n_points: int
    seed: int
    created_at: str


class TrainRequest(BaseModel):
    dataset_id: str
    lr: float = Field(default=0.01, gt=0)
    batch_size: int = Field(default=32, ge=1, le=10_000)
    epochs: int = Field(default=100, ge=1, le=5_000)


class Metrics(BaseModel):
    mse: Optional[float] = None
    mae: Optional[float] = None
    r2: Optional[float] = None


class TrainResponse(BaseModel):
    run_id: str
    status: str
    metrics: Metrics
    weights: dict


class RunResponse(BaseModel):
    id: str
    dataset_id: str
    lr: float
    batch_size: int
    epochs: int
    status: str
    mse: Optional[float] = None
    mae: Optional[float] = None
    r2: Optional[float] = None
    weights_json: Optional[dict] = None
    loss_history: list[Optional[float]] = []
    created_at: str


class PredictRequest(BaseModel):
    run_id: str
    x: list[float] = Field(min_length=1, max_length=1_000)


class PredictResponse(BaseModel):
    run_id: str
    x: list[float]
    yhat: list[float]


class HealthResponse(BaseModel):
    status: str
    model_loader: bool
    supabase: bool


class VersionResponse(BaseModel):
    git_sha: str
    pytorch_version: str
    supabase_project_ref: str
