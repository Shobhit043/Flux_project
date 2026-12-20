"""FastAPI endpoint tests for job-based generation, inpainting, auth, health, and metrics."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient
from tests.conftest import FakeFluxPipeline, make_mask_b64, make_png_b64

from genfillx.api.main import create_app
from genfillx.config import Settings
from genfillx.utils.images import decode_image_base64


def _poll_until_done(
    client: TestClient,
    job_id: str,
    headers: dict[str, str] | None = None,
) -> dict:
    for _ in range(100):
        resp = client.get(f"/jobs/{job_id}", headers=headers or {})
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in ("COMPLETED", "FAILED"):
            return data
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not finish")


def test_health_and_metrics_endpoints(api_client: TestClient) -> None:
    health = api_client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["worker_running"] is True

    metrics = api_client.get("/metrics")
    assert metrics.status_code == 200
    m = metrics.json()
    assert "requests" in m
    assert "gpu" in m
    assert "jobs_by_status" in m


def test_generate_job_lifecycle_and_png_result(api_client: TestClient) -> None:
    submit = api_client.post(
        "/generate",
        json={"prompt": "A glowing crystal forest", "steps": 4, "height": 256, "width": 256},
    )
    assert submit.status_code == 202
    job_id = submit.json()["job_id"]

    status_data = _poll_until_done(api_client, job_id)
    assert status_data["status"] == "COMPLETED"

    res_json = api_client.get(f"/jobs/{job_id}/result")
    assert res_json.status_code == 200
    img = decode_image_base64(res_json.json()["image"])
    assert img.size == (256, 256)

    res_png = api_client.get(f"/jobs/{job_id}/result?response_format=png")
    assert res_png.status_code == 200
    assert res_png.headers["content-type"] == "image/png"


def test_inpaint_job_lifecycle(api_client: TestClient) -> None:
    submit = api_client.post(
        "/inpaint",
        json={
            "input_image": make_png_b64(256, 256),
            "mask_image": make_mask_b64(256, 256),
            "prompt": "A red ceramic mug",
            "steps": 10,
        },
    )
    assert submit.status_code == 202
    job_id = submit.json()["job_id"]

    status_data = _poll_until_done(api_client, job_id)
    assert status_data["status"] == "COMPLETED"

    res = api_client.get(f"/jobs/{job_id}/result")
    assert res.status_code == 200
    assert decode_image_base64(res.json()["image"]).size == (256, 256)


def test_validation_and_error_status_codes(api_client: TestClient) -> None:
    # Non-multiple of 16
    r1 = api_client.post(
        "/generate",
        json={"prompt": "test", "steps": 4, "height": 513, "width": 512},
    )
    assert r1.status_code == 422

    # Exceeds max_steps=30
    r2 = api_client.post(
        "/generate",
        json={"prompt": "test", "steps": 45, "height": 512, "width": 512},
    )
    assert r2.status_code == 422

    # Empty mask rejected
    r3 = api_client.post(
        "/inpaint",
        json={
            "input_image": make_png_b64(256, 256),
            "mask_image": make_mask_b64(256, 256, fill=0),
            "prompt": "fill",
            "steps": 10,
        },
    )
    assert r3.status_code == 422

    # Unknown job
    assert api_client.get("/jobs/does-not-exist").status_code == 404
    assert api_client.get("/jobs/does-not-exist/result").status_code == 404


def test_api_key_authentication_and_failed_job_status(fake_loader) -> None:
    cfg = Settings(api_key="secret-token-123", allow_cpu_fallback=True, log_format="text")
    failing_pipe = FakeFluxPipeline(mode="generation", should_fail=True)
    app = create_app(settings=cfg, loader_fn=lambda _k, _s: failing_pipe)

    with TestClient(app) as client:
        assert client.post("/generate", json={"prompt": "hi"}).status_code == 401
        assert (
            client.post(
                "/generate",
                json={"prompt": "hi"},
                headers={"X-API-Key": "wrong"},
            ).status_code
            == 403
        )
        ok = client.post(
            "/generate",
            json={"prompt": "hi", "steps": 4, "height": 256, "width": 256},
            headers={"Authorization": "Bearer secret-token-123"},
        )
        assert ok.status_code == 202
        job_id = ok.json()["job_id"]
        done = _poll_until_done(client, job_id, headers={"X-API-Key": "secret-token-123"})
        assert done["status"] == "FAILED"
        res = client.get(f"/jobs/{job_id}/result", headers={"X-API-Key": "secret-token-123"})
        assert res.status_code == 500
