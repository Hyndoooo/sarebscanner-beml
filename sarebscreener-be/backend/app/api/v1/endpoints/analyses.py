
import io
import uuid
from decimal import Decimal
from datetime import datetime, timezone
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from app.database import get_db
from app.core.security import get_current_user
from app.models import User, ModelVersion, Batch, Analysis
from app.services.ml_service import predict_rice_image


router = APIRouter()

MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB

MODEL_VERSION_NAME = "KNN-PSO-v1"
MODEL_ALGORITHM = "KNN-PSO"
MODEL_FEATURE_COUNT = 27
MODEL_ACCURACY = Decimal("0.9736")


class AnalysisResponse(BaseModel):
    id: uuid.UUID
    status: str
    grade: str
    confidence: float | None
    probabilities: dict[str, float]
    selected_feature_count: int
    model_version: str
    sample_code: str | None
    batch_id: uuid.UUID | None
    created_at: datetime
    finished_at: datetime | None


def validate_image(content: bytes) -> str:
    """
    Memvalidasi gambar dan mengembalikan ekstensi file.
    """

    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File gambar kosong.",
        )

    if len(content) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="Ukuran gambar maksimal 10 MB.",
        )

    try:
        image = Image.open(io.BytesIO(content))
        image.verify()

        image_format = image.format

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File yang dikirim bukan gambar valid.",
        )

    allowed_formats = {
        "JPEG": ".jpg",
        "PNG": ".png",
        "BMP": ".bmp",
    }

    if image_format not in allowed_formats:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Format gambar harus JPEG, PNG, atau BMP.",
        )

    return allowed_formats[image_format]


def synchronize_user(
    db: Session,
    current_user: dict[str, Any],
) -> User:
    """
    Memastikan pengguna Firebase tersedia di PostgreSQL.
    """

    uid = current_user["uid"]
    email = current_user.get("email")

    if not email:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Akun Firebase tidak memiliki email.",
        )

    full_name = (
        current_user.get("full_name")
        or email.split("@")[0]
        or "Pengguna SarebScanner"
    )

    user = db.query(User).filter(
        User.firebase_uid == uid
    ).first()

    if user is None:
        user = User(
            firebase_uid=uid,
            full_name=full_name[:100],
            email=email,
            photo_url=current_user.get("photo_url"),
            auth_provider="firebase",
            last_login_at=datetime.now(timezone.utc),
        )
        db.add(user)

    else:
        user.full_name = full_name[:100]
        user.email = email
        user.photo_url = current_user.get("photo_url")
        user.last_login_at = datetime.now(timezone.utc)

    db.flush()

    return user


def get_active_model_version(db: Session) -> ModelVersion:
    """
    Memastikan versi KNN-PSO tersedia di database.
    """

    model_version = db.query(ModelVersion).filter(
        ModelVersion.name == MODEL_VERSION_NAME
    ).first()

    if model_version is None:
        model_version = ModelVersion(
            name=MODEL_VERSION_NAME,
            algorithm=MODEL_ALGORITHM,
            n_features=MODEL_FEATURE_COUNT,
            accuracy_val=MODEL_ACCURACY,
            is_active=True,
        )
        db.add(model_version)

    else:
        model_version.algorithm = MODEL_ALGORITHM
        model_version.n_features = MODEL_FEATURE_COUNT
        model_version.accuracy_val = MODEL_ACCURACY
        model_version.is_active = True

    # Pastikan hanya versi model ini yang aktif.
    db.query(ModelVersion).filter(
        ModelVersion.id != model_version.id
    ).update(
        {"is_active": False},
        synchronize_session=False,
    )

    db.flush()

    return model_version


@router.post(
    "",
    response_model=AnalysisResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_analysis(
    image: UploadFile = File(...),
    sample_code: str | None = Form(default=None),
    batch_id: str | None = Form(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Upload gambar dan klasifikasi kualitas beras menggunakan KNN-PSO.
    """

    content = await image.read(MAX_IMAGE_SIZE + 1)

    extension = validate_image(content)

    parsed_batch_id = None

    if batch_id:
        try:
            parsed_batch_id = uuid.UUID(batch_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Format batch_id tidak valid.",
            )

    try:
        user = synchronize_user(db, current_user)

        if parsed_batch_id:
            batch = db.query(Batch).filter(
                Batch.id == parsed_batch_id,
                Batch.user_uid == user.firebase_uid,
            ).first()

            if batch is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Batch tidak ditemukan.",
                )

        model_version = get_active_model_version(db)

        # Menyimpan gambar sementara untuk diproses model ML.
        import tempfile
        from pathlib import Path

        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=True,
        ) as temp_file:

            temp_file.write(content)
            temp_file.flush()

            prediction = await run_in_threadpool(
                predict_rice_image,
                temp_file.name,
            )

        confidence = prediction.get("confidence")

        confidence_db = (
            Decimal(str(confidence)) / Decimal("100")
            if confidence is not None
            else None
        )

        probabilities = prediction.get("probabilities") or {}

        analysis = Analysis(
            user_uid=user.firebase_uid,
            batch_id=parsed_batch_id,
            model_version_id=model_version.id,
            sample_code=sample_code,
            image_url=None,
            status="done",
            stage="completed",
            progress=100,
            grade=prediction["quality"],
            confidence=confidence_db,
            features={
                "label_id": prediction.get("label_id"),
                "probabilities": probabilities,
                "selected_feature_count": prediction[
                    "selected_feature_count"
                ],
            },
            finished_at=datetime.now(timezone.utc),
        )

        db.add(analysis)
        db.commit()
        db.refresh(analysis)

        return AnalysisResponse(
            id=analysis.id,
            status=analysis.status,
            grade=analysis.grade,
            confidence=(
                float(analysis.confidence) * 100
                if analysis.confidence is not None
                else None
            ),
            probabilities=probabilities,
            selected_feature_count=prediction[
                "selected_feature_count"
            ],
            model_version=model_version.name,
            sample_code=analysis.sample_code,
            batch_id=analysis.batch_id,
            created_at=analysis.created_at,
            finished_at=analysis.finished_at,
        )

    except HTTPException:
        db.rollback()
        raise

    except Exception as exc:
        db.rollback()

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Proses analisis gagal: {str(exc)}",
        ) from exc

    finally:
        await image.close()
