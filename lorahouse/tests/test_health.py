"""Health, readiness, docs and vocab."""

from lorahouse import readiness


def test_healthz(client) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}


def test_readyz_ok(client) -> None:
    resp = client.get("/readyz")
    assert resp.status_code == 200 and resp.json()["checks"]["database"] is True


def test_readyz_failing_check(client, monkeypatch) -> None:
    monkeypatch.setattr(readiness, "_CHECKS", {"embeddings": lambda app: False})
    resp = client.get("/readyz")
    assert resp.status_code == 503
    assert resp.json() == {"status": "unavailable", "checks": {"database": True, "embeddings": False}}


def test_docs_and_openapi(client) -> None:
    assert client.get("/docs").status_code == 200
    spec = client.get("/openapi.json").json()
    assert "/v1/pools/{ns}/{name}/pull" in spec["paths"]
    assert "ErrorEnvelope" in spec["components"]["schemas"]


def test_metrics(client) -> None:
    assert client.get("/metrics/").status_code == 200


def test_vocab_public(client) -> None:
    body = client.get("/v1/vocab").json()
    assert "text-to-sql" in body["tasks"] and "medical" in body["domains"]
    assert "Qwen/Qwen2.5-7B-Instruct" in body["base_models"] and "MIT" in body["licenses"]
