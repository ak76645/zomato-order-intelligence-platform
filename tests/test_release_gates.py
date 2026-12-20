
from pathlib import Path

from fastapi.testclient import TestClient
from app.main import app

ROOT = Path(__file__).resolve().parent.parent

client = TestClient(app)


REQUIRED_ARTIFACTS = [
    "requirements.txt",
    "Dockerfile",
    "README.md",
    "app/main.py",
    "app/api.py",
    "app/rag_assistant.py",
    "guardrails/input_guard.py",
    "models/eta_pipeline.joblib",
    "models/cancellation_pipeline.joblib",
    "models/cancellation_threshold.json",
    "models/anomaly_isolation_forest.joblib",
    "models/cancellation_tree_pipeline.joblib",
    "data/help_center.json",
    "data/golden_set.json",
    "outputs/rag_evaluation_results.json",
    "reports/partA_data_audit.md",
    "reports/partB_eta_model.md",
    "reports/partB_cancellation_model.md",
    "reports/partC_anomaly_detection.md",
    "reports/partC_customer_segmentation.md",
    "reports/partC_restaurant_recommender.md",
    "reports/partD_rag_assistant.md",
    "reports/partE_serving_mlops_responsible_ai.md",
]


def test_required_artifacts_exist():
    missing = [
        path for path in REQUIRED_ARTIFACTS
        if not (ROOT / path).is_file()
    ]
    assert not missing, f"Missing release artifacts: {missing}"


def test_api_health_release_gate():
    response = client.get("/health")

    assert response.status_code == 200

    health = response.json()

    assert health["status"] == "healthy"
    assert health["eta_model_loaded"] is True
    assert health["cancellation_model_loaded"] is True
    assert health["support_system_loaded"] is True


def test_api_documentation_available():
    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    expected_routes = [
        "/health",
        "/info",
        "/predict/eta",
        "/predict/cancel-risk",
        "/support/ask",
    ]

    for route in expected_routes:
        assert route in schema["paths"], f"Missing API route: {route}"
