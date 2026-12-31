from fastapi.testclient import TestClient

from fraud_xai.serving.api import app


def test_health():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["author"] == "Abhishek Kumar"
