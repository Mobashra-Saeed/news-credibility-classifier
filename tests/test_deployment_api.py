import hashlib
from pathlib import Path

import pytest

import api.index as deployment
from api.research_normalization import normalize_text as deployment_normalize
from research_v2.prepare_dataset import normalize_text as research_normalize


@pytest.fixture
def client():
    deployment.app.config.update(TESTING=True)
    return deployment.app.test_client()


def test_research_preprocessing_matches_research_v2():
    samples = [
        "HTTP://example.com <b>Article</b> 2026!",
        "WASHINGTON (Reuters) - Senate passed legislation today.",
        "www.example.com [bracket] <i>Text</i>",
    ]
    for text in samples:
        assert deployment_normalize(text) == research_normalize(text)


def test_research_artifact_checksum_and_pipeline():
    project_root = Path(deployment.root_dir)
    copied = project_root / "api" / "research_svc.joblib"
    original = (
        project_root
        / "research_v2"
        / "output"
        / "artifacts"
        / "linear_svc_unigram.joblib"
    )
    assert hashlib.sha256(copied.read_bytes()).digest() == hashlib.sha256(
        original.read_bytes()
    ).digest()
    pipeline = deployment.load_research_pipeline()
    assert pipeline.named_steps["tfidf"] is not deployment.vectorizer
    assert len(pipeline.named_steps["tfidf"].vocabulary_) == 89358


@pytest.mark.parametrize("model", ["gbc", "lr", "research_svc"])
def test_all_models_predict(client, model):
    response = client.post(
        "/api/predict",
        json={
            "text": "WASHINGTON (Reuters) - The Senate passed legislation today.",
            "model": model,
        },
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["status"] == "success"
    assert payload["model"] == model
    assert payload["prediction"] in {"Fake News", "Not A Fake News"}
    if model == "research_svc":
        assert payload["confidence"] is None
    else:
        assert isinstance(payload["confidence"], float)


@pytest.mark.parametrize("model", ["gbc", "lr", "research_svc"])
def test_metrics_for_all_models(client, model):
    response = client.get(f"/api/metrics?model={model}")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["model"] == model
    assert isinstance(payload["classification_report"], dict)
    if model == "research_svc":
        assert payload["external_accuracy"] == 0.5252918287937743


def test_empty_input_is_rejected(client):
    response = client.post(
        "/api/predict",
        json={"text": "   ", "model": "research_svc"},
    )
    assert response.status_code == 400
    assert response.get_json()["status"] == "error"


def test_invalid_json_and_model_are_rejected(client):
    invalid_json = client.post(
        "/api/predict",
        data="not-json",
        content_type="application/json",
    )
    assert invalid_json.status_code == 400

    invalid_model = client.post(
        "/api/predict",
        json={"text": "Article text", "model": "unknown"},
    )
    assert invalid_model.status_code == 400


def test_missing_research_artifact_returns_404(client, monkeypatch, tmp_path):
    monkeypatch.setattr(
        deployment,
        "research_artifact_path",
        str(tmp_path / "missing.joblib"),
    )
    monkeypatch.setattr(deployment, "research_pipeline", None)
    response = client.post(
        "/api/predict",
        json={"text": "Article text", "model": "research_svc"},
    )
    assert response.status_code == 404
    assert response.get_json()["status"] == "error"


def test_research_svc_is_default_and_frontend_is_updated():
    assert deployment.primary_model == "research_svc"
    html = (
        deployment.root_dir
        and open(
            deployment.root_dir + "/public/index.html",
            encoding="utf-8",
        ).read()
    )
    assert 'value="research_svc" selected' in html
    assert (
        '<span id="selectedModelLabel">Research LinearSVC (experimental)</span>'
        in html
    )
    assert '<div class="confidence-section" hidden>' in html
    assert "Illustrative Real-Pattern Sample" in html
    assert "Illustrative Fake-Pattern Sample" in html
    assert "Reserved ISOT test accuracy" in html
    assert "FA-KES external accuracy" in html
    assert 'name="viewport"' in html
    assert "Gradient Boosting Classifier</span>" not in html
