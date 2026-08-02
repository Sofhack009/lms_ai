# tests/test_api.py

import pytest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.api.routes.predictor import predictor_service
from backend.app import config

client = TestClient(app)

# Dynamically get the expected feature dimension
expected_dim = predictor_service.input_dim

# ----------------------------
# Health Endpoints
# ----------------------------
@pytest.mark.parametrize("endpoint", [
    "/api/v1/predict/health",
    "/predictor/predict",
])
def test_health_endpoints(endpoint):
    response = client.get(endpoint)
    assert response.status_code == 200

@pytest.mark.parametrize("features", [
    [],
    ["a"] * predictor_service.input_dim,
    [[0.1] * predictor_service.input_dim, ["bad", 0.1]],
])
def test_predict_invalid_inputs(features):
    response = client.post("/api/v1/predict/", json={"features": features})
    assert response.status_code == 422

def test_predict_single_sample():
    features = [0.2] * predictor_service.input_dim
    print("Model expects:", predictor_service.input_dim)
    response = client.post("/api/v1/predict/", json={"features": features})
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert "label" in data[0] and "confidence" in data[0]

def test_predict_batch_samples():
    features = [[0.1] * predictor_service.input_dim, [0.3] * predictor_service.input_dim]
    response = client.post("/api/v1/predict/", json={"features": features})
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert "label" in data[0] and "confidence" in data[0]


def test_predict_no_features_key():
    response = client.post(
        "/api/v1/predict/",
        json={}
    )
    assert response.status_code == 422

# ----------------------------
# /api/profile/analyze
# ----------------------------
def test_profile_analysis():
    response = client.post(
        "/api/profile/analyze",
        json={
            "name": "Test User",
            "responses": ["A", "B", "C"],
            "timestamp": "2025-06-25T12:00:00"
        }
    )
    assert response.status_code == 200
    body = response.json()
    assert "profile_type" in body and "ml_analysis" in body

# ----------------------------
# /api/learning-path/generate
# ----------------------------
def test_learning_path_generation():
    response = client.post(
        "/api/learning-path/generate",
        json={"profile_type": "Expert Learner"}
    )
    assert response.status_code == 200
    assert "path_data" in response.json()

def test_env_config():
    assert config.settings is not None
    
def test_vector_prediction():
    payload = {"features": [60, 70, 80, 90, 100]}
    response = client.post("/", json=payload)
    assert response.status_code in [200, 503]  # Depends on model availability

def test_structured_prediction_missing_field():
    payload = {"score_1": 60, "score_2": 70}
    response = client.post("/predictor/predict", json=payload)
    assert response.status_code in [400, 503]  # 400 if predictor ready, else 503