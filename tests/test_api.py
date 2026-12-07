import pytest
from fastapi.testclient import TestClient

from src.serving.model_service import InvalidDomain, ModelService, normalise_domain, risk_label


@pytest.fixture(scope="module")
def client(model_dir, tmp_path_factory, monkeypatch_module):
    monkeypatch_module.setenv("MODEL_DIR", str(model_dir))
    monkeypatch_module.setenv("LOG_DIR", str(tmp_path_factory.mktemp("logs")))
    from src.api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_normalise_domain():
    assert normalise_domain("HTTPS://Mail.Example.com:443/path?q=1") == "mail.example.com"
    assert normalise_domain("  google.com. ") == "google.com"
    for bad in ["", "   ", "bad$x.com", "a" * 300]:
        with pytest.raises(InvalidDomain):
            normalise_domain(bad)


def test_risk_label():
    assert [risk_label(p, (0.5, 0.85)) for p in (0.1, 0.6, 0.9)] == ["Low", "Medium", "High"]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert set(body["models_loaded"]) == {"baseline", "charlm"}


def test_predict_single_and_batch(client):
    r = client.post("/predict", json={"domain": "google.com", "domains": ["x9k2q8zz7w1p.net"], "explain": True})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2 and body["model"] == "baseline"
    for p in body["predictions"]:
        assert 0.0 <= p["dga_probability"] <= 1.0
        assert p["risk"] in {"Low", "Medium", "High"}
        assert set(p["model_scores"]) == {"baseline", "charlm"}
        assert p["char_surprise"][-1]["char"] == "<eos>"
    google, dga = body["predictions"]
    assert google["text"] == "google"
    assert dga["dga_probability"] > google["dga_probability"]


@pytest.mark.parametrize("payload", [{}, {"domains": []}, {"domain": "bad$domain.com"}])
def test_predict_rejects_bad_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_metrics_and_summary(client):
    client.post("/predict", json={"domains": ["github.com", "qwzx8k3j2m.ru"]})
    text = client.get("/metrics").text
    assert "dgahunter_http_requests_total" in text
    assert 'dgahunter_predictions_total{risk=' in text
    assert "dgahunter_http_request_latency_seconds_bucket" in text
    assert client.get("/monitoring/summary").json()["window"] >= 2


def test_service_falls_back_when_models_missing(tmp_path):
    svc = ModelService(model_dir=tmp_path)
    svc.load()
    assert not svc.ready and "baseline" in svc.load_errors
