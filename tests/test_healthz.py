"""Smoke test for GET /healthz (Supabase ping mocked, no network)."""

from fastapi.testclient import TestClient

from api import db, main


def test_healthz_returns_200_when_dependencies_up(monkeypatch):
    monkeypatch.setattr(db, "ping", lambda: True)
    client = TestClient(main.app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loader"] is True
    assert body["supabase"] is True


def test_healthz_returns_503_when_supabase_down(monkeypatch):
    monkeypatch.setattr(db, "ping", lambda: False)
    client = TestClient(main.app)
    resp = client.get("/healthz")
    assert resp.status_code == 503
