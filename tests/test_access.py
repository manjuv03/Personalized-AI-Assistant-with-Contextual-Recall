"""The optional access code protects the data routes but not the page or health check."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.api import app  # noqa: E402


def test_open_when_no_code_is_set(monkeypatch):
    monkeypatch.delenv("ACCESS_CODE", raising=False)
    client = TestClient(app)
    assert client.get("/health").status_code == 200


def test_data_routes_need_the_code(monkeypatch):
    monkeypatch.setenv("ACCESS_CODE", "letmein")
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/users/demo/memories").status_code == 401
    assert client.get("/users/demo/memories", headers={"X-Access-Code": "wrong"}).status_code == 401
    assert client.post("/chat", json={"message": "hi"}).status_code == 401
