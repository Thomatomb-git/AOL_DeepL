"""Automated API tests for the FastAPI Web Backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from web.app import app

client = TestClient(app)


def test_index_and_health() -> None:
    resp_html = client.get("/")
    assert resp_html.status_code == 200
    assert "2D Wind &amp; Obstacle Basketball" in resp_html.text

    resp_health = client.get("/api/health")
    assert resp_health.status_code == 200
    data = resp_health.json()
    assert data["status"] == "ok"
    assert data["arena"]["width"] == 800.0


def test_level_generation_and_human_shoot() -> None:
    lvl_resp = client.post(
        "/api/level",
        json={"difficulty": "hard", "terrain_type": "hill_to_valley", "wind_x": -80.0, "num_clouds": 2, "seed": 42},
    )
    assert lvl_resp.status_code == 200
    level = lvl_resp.json()["level"]
    assert level["wind_x"] == -80.0
    assert level["terrain"]["terrain_type"] == "hill_to_valley"

    shoot_resp = client.post("/api/shoot", json={"level": level, "angle_deg": 52.0, "power": 0.65})
    assert shoot_resp.status_code == 200
    result = shoot_resp.json()["result"]
    assert len(result["trajectory"]) > 5
    assert "scored" in result
    assert "min_dist_to_hoop" in result


def test_benchmark_level_and_ai_shoot_random() -> None:
    lvl_resp = client.post("/api/level", json={"benchmark": "val", "benchmark_index": 3})
    assert lvl_resp.status_code == 200
    body = lvl_resp.json()
    assert body["benchmark"] == "val"
    assert body["benchmark_total"] == 200

    ai_resp = client.post("/api/ai-shoot", json={"level": body["level"], "model_id": "random_agent"})
    assert ai_resp.status_code == 200
    ai_body = ai_resp.json()
    assert ai_body["model_id"] == "random_agent"
    assert ai_body["inference_ms"] is not None
    assert len(ai_body["result"]["trajectory"]) > 3
