# from fastapi import APIRouter

# from app.api.v1.endpoints.auth import router as auth_router

# api_router = APIRouter(prefix="/api/v1")
# api_router.include_router(auth_router, prefix="/auth", tags=["Authentication"])


from fastapi import APIRouter

from app.api.v1.endpoints.auth import router as auth_router
from app.api.v1.endpoints.analyses import router as analyses_router


api_router = APIRouter(prefix="/api/v1")

api_router.include_router(
    auth_router,
    prefix="/auth",
    tags=["Authentication"],
)

api_router.include_router(
    analyses_router,
    prefix="/analyses",
    tags=["Analyses"],
)
