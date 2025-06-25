import pytest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

@pytest.fixture
def valid_payload():
    return {
        "name": "Test User",
        "responses": ["Q1_A", "Q2_B", "Q3_C", "Q4_D"],
        "timestamp": "2025-06-25T12:00:00"
    }

@pytest.fixture
def invalid_payload_missing_field():
    return {
        "name": "Incomplete User",
        # Missing 'responses'
        "timestamp": "2025-06-25T12:00:00"
    }

@pytest.fixture
def edge_case_payload():
    return {
        "name": "Edge User",
        "responses": [],
        "timestamp": "2025-06-25T12:00:00"
    }

def test_analyze_profile_valid(valid_payload):
    response = client.post("/api/profile/analyze", json=valid_payload)
    assert response.status_code == 200
    data = response.json()
    assert "profile_type" in data
    assert "ml_analysis" in data
    assert "timestamp" in data

def test_analyze_profile_missing_field(invalid_payload_missing_field):
    response = client.post("/api/profile/analyze", json=invalid_payload_missing_field)
    assert response.status_code == 422

def test_analyze_profile_edge_case(edge_case_payload):
    response = client.post("/api/profile/analyze", json=edge_case_payload)
    assert response.status_code == 200
    assert response.json()["profile_type"] == "Basic Learner"
