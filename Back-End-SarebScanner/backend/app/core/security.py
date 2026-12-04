from functools import lru_cache
from typing import Any

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from firebase_admin import auth, exceptions as firebase_exceptions
from google.auth import exceptions as google_auth_exceptions
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token

from app.core.firebase import (
    get_firebase_app,
    get_firebase_project_id,
    has_service_account_credentials,
)

bearer_scheme = HTTPBearer(auto_error=False)


@lru_cache(maxsize=1)
def _get_google_auth_request() -> google_requests.Request:
    return google_requests.Request()


def _verify_firebase_id_token(token: str) -> dict[str, Any]:
    if has_service_account_credentials():
        firebase_app = get_firebase_app()
        return auth.verify_id_token(
            token,
            app=firebase_app,
            check_revoked=True,
        )

    project_id = get_firebase_project_id()
    if not project_id:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Konfigurasi Firebase backend belum tersedia.",
        )

    claims = dict(
        google_id_token.verify_firebase_token(
            token,
            _get_google_auth_request(),
            audience=project_id,
        )
    )
    if "uid" not in claims and isinstance(claims.get("sub"), str):
        claims["uid"] = claims["sub"]
    return claims


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict[str, Any]:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Bearer token diperlukan",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        claims = _verify_firebase_id_token(credentials.credentials)
    except HTTPException:
        raise
    except (
        auth.CertificateFetchError,
        google_auth_exceptions.TransportError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gagal menghubungi layanan autentikasi Firebase.",
        ) from exc
    except (
        auth.InvalidIdTokenError,
        auth.RevokedIdTokenError,
        auth.UserDisabledError,
        google_auth_exceptions.InvalidValue,
        ValueError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Firebase ID Token tidak valid atau sudah kedaluwarsa",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except (
        google_auth_exceptions.GoogleAuthError,
        firebase_exceptions.FirebaseError,
        RuntimeError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Konfigurasi Firebase Admin di backend tidak valid.",
        ) from exc

    uid = claims.get("uid")
    if not isinstance(uid, str) or not uid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Firebase ID Token tidak memiliki UID yang valid",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return {
        "uid": uid,
        "email": claims.get("email"),
        "full_name": claims.get("name"),
        "photo_url": claims.get("picture"),
        "email_verified": bool(claims.get("email_verified", False)),
    }
