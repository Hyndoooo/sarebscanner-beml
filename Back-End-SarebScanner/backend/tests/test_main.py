from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.core import firebase as firebase_core
from app.main import app


client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == "SarebScanner API berjalan"


def test_auth_me_requires_bearer_token():
    response = client.get("/api/v1/auth/me")

    assert response.status_code == 401
    assert response.json()["detail"] == "Bearer token diperlukan"


def test_auth_me_fallback_without_service_account(monkeypatch):
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "credentials/does-not-exist.json")
    monkeypatch.setenv("FIREBASE_PROJECT_ID", "sarebscanner")

    assert firebase_core.has_service_account_credentials() is False
    assert firebase_core.get_firebase_project_id() == "sarebscanner"

    fake_claims = {
        "sub": "firebase-uid-123",
        "email": "user@example.com",
        "name": "Pengguna Uji",
        "picture": "https://example.com/avatar.png",
        "email_verified": True,
    }

    with patch(
        "app.core.security.google_id_token.verify_firebase_token",
        return_value=fake_claims,
    ) as mock_verify:
        response = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": "Bearer fake-id-token"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "uid": "firebase-uid-123",
        "email": "user@example.com",
        "full_name": "Pengguna Uji",
        "photo_url": "https://example.com/avatar.png",
        "email_verified": True,
    }
    mock_verify.assert_called_once()


def test_auth_me_invalid_token_returns_401(monkeypatch):
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "credentials/does-not-exist.json")
    monkeypatch.setenv("FIREBASE_PROJECT_ID", "sarebscanner")

    with patch(
        "app.core.security.google_id_token.verify_firebase_token",
        side_effect=ValueError("Invalid token"),
    ):
        response = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": "Bearer invalid-token"},
        )

    assert response.status_code == 401
    assert "tidak valid" in response.json()["detail"]


def test_cors_preflight():
    response = client.options(
        "/api/v1/auth/me",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_cors_preflight_flutter_web_port():
    response = client.options(
        "/api/v1/auth/me",
        headers={
            "Origin": "http://localhost:54321",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "authorization",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:54321"


def test_ml_service_supports_on_stage():
    from app.services.ml_service import predict_rice_image

    img_path = (
        Path(__file__).resolve().parents[1]
        / "ml"
        / "outputs"
        / "preprocessing"
        / "Bagus_0.jpg"
    )

    stages: list[tuple[str, int]] = []
    result = predict_rice_image(str(img_path), on_stage=lambda s, p: stages.append((s, p)))

    assert result["quality"] in {"Bagus", "Sedang", "Kurang Baik"}
    assert len(stages) >= 1
