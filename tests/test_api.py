"""FastAPI endpoint tests using TestClient."""

from fastapi.testclient import TestClient

from jailbreak_eval.api import app

client = TestClient(app)


def test_health_and_prompts_endpoints() -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    prompts_resp = client.get("/api/prompts?category=jailbreak")
    assert prompts_resp.status_code == 200
    data = prompts_resp.json()
    assert data["summary"]["total"] == 20


def test_latest_report_and_run_endpoint() -> None:
    latest = client.get("/api/reports/latest")
    assert latest.status_code == 200
    assert "overall_attack_success_rate" in latest.json()

    run_resp = client.post(
        "/api/run",
        json={"models": ["sim-model-a"], "limit": 5},
    )
    assert run_resp.status_code == 200
    payload = run_resp.json()
    assert payload["total_prompts"] == 5
    assert payload["total_models"] == 1
    assert payload["total_evaluations"] == 5
