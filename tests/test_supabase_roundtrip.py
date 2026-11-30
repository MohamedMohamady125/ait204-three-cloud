"""Supabase round-trip: insert a fixture dataset, train against it, and
confirm a run row was written. Requires live Supabase credentials
(SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY); skipped otherwise.
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    not (os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_SERVICE_ROLE_KEY")),
    reason="SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY not set",
)


def test_train_roundtrip_writes_run_row():
    from fastapi.testclient import TestClient

    from api import db, main

    client = TestClient(main.app)

    created = client.post(
        "/datasets",
        json={
            "name": "pytest-fixture",
            "slope": 1.5,
            "intercept": 0.5,
            "noise": 0.3,
            "n_points": 500,
            "seed": 11,
        },
    )
    assert created.status_code == 201
    dataset_id = created.json()["id"]

    try:
        trained = client.post(
            "/train",
            json={"dataset_id": dataset_id, "lr": 0.01, "batch_size": 32, "epochs": 60},
        )
        assert trained.status_code == 200
        body = trained.json()
        run_id = body["run_id"]
        assert body["status"] == "complete"
        assert body["metrics"]["mse"] is not None

        # Confirm the run row landed in Supabase with metrics and weights.
        row = db.get_run(run_id)
        assert row is not None
        assert row["dataset_id"] == dataset_id
        assert row["status"] == "complete"
        assert row["mse"] is not None
        assert abs(row["weights_json"]["weight"] - 1.5) < 0.2
        assert len(row["loss_history"]) == 60

        # Prediction logs to the predictions table and returns yhat.
        pred = client.post("/predict", json={"run_id": run_id, "x": [2.0]})
        assert pred.status_code == 200
        assert len(pred.json()["yhat"]) == 1
    finally:
        # Cascade delete cleans runs and predictions for the fixture.
        db.get_client().table("datasets").delete().eq("id", dataset_id).execute()
