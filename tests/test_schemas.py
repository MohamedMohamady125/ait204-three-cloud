"""Request-schema tests for /predict."""

import pytest
from pydantic import ValidationError

from shared.schemas import PredictRequest, TrainRequest


def test_predict_request_accepts_valid_payload():
    req = PredictRequest(run_id="abc-123", x=[1.0, 2.5, -3.0])
    assert req.run_id == "abc-123"
    assert req.x == [1.0, 2.5, -3.0]


def test_predict_request_rejects_missing_run_id():
    with pytest.raises(ValidationError):
        PredictRequest(x=[1.0])


def test_predict_request_rejects_empty_feature_vector():
    with pytest.raises(ValidationError):
        PredictRequest(run_id="abc", x=[])


def test_predict_request_rejects_non_numeric_features():
    with pytest.raises(ValidationError):
        PredictRequest(run_id="abc", x=["not-a-number"])


def test_train_request_rejects_nonpositive_lr():
    with pytest.raises(ValidationError):
        TrainRequest(dataset_id="abc", lr=0.0)
