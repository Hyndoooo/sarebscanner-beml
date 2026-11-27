from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.core.security import get_current_user

router = APIRouter()


class AuthenticatedUserResponse(BaseModel):
    uid: str
    email: str | None = None
    full_name: str | None = None
    photo_url: str | None = None
    email_verified: bool


@router.get("/me", response_model=AuthenticatedUserResponse)
def get_authenticated_user(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> AuthenticatedUserResponse:
    return AuthenticatedUserResponse(**current_user)
