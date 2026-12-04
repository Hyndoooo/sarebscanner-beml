import csv
import io
import mimetypes
import os
import shutil
import uuid
from decimal import Decimal
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from app.database import SessionLocal, get_db
from app.core.security import get_current_user
from app.models import User, ModelVersion, Batch, Analysis
from app.services.ml_service import get_model_info, predict_rice_image


router = APIRouter()

MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB

FALLBACK_MODEL_NAME = "KNN-PSO"

# Folder penyimpanan gambar.
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", "/app/storage")) / "analyses"

IMAGE_NAMES = {"original", "enhanced", "segmentation", "mask"}

VALID_GRADES = ("Bagus", "Sedang", "Kurang Baik")
VALID_STATUSES = ("processing", "done", "failed", "cancelled")

EXPORT_MAX_ROWS = 5000

# Sel yang diawali karakter ini dibaca Excel/Sheets sebagai rumus.
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class AnalysisResponse(BaseModel):
    id: uuid.UUID
    status: str
    stage: str | None = None
    progress: int = 0
    grade: str | None = None
    confidence: float | None = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    selected_feature_count: int = 0
    model_version: str
    model_info: dict[str, Any] = Field(default_factory=dict)
    sample_code: str | None = None
    batch_id: uuid.UUID | None = None
    error_message: str | None = None
    images: dict[str, str] = Field(default_factory=dict)
    explanation: dict[str, Any] | None = None
    nearest_distance: float | None = None
    created_at: datetime
    finished_at: datetime | None = None


class AnalysisSummaryResponse(BaseModel):
    """Ringkasan riwayat milik pengguna (hanya analisis berstatus done)."""

    total: int
    month_total: int
    month_avg_confidence: float | None = None
    month_by_grade: dict[str, int] = Field(default_factory=dict)


def _csv_safe(value: Any) -> str:
    """Menetralkan sel CSV agar tidak dieksekusi sebagai rumus."""

    if value is None:
        return ""

    text = str(value)

    if text.startswith(_CSV_FORMULA_PREFIXES):
        return "'" + text

    return text


def build_analyses_csv(analyses: list[Analysis], tz: timezone) -> str:
    """Membuat isi CSV rekap analisis (waktu ditampilkan pada zona tz)."""

    buffer = io.StringIO()
    writer = csv.writer(buffer)

    writer.writerow(
        [
            "Kode Sampel",
            "Tanggal",
            "Mutu",
            "Keyakinan (%)",
            "Model",
            "Jumlah Fitur Terpilih",
            "Ringkasan",
        ]
    )

    for a in analyses:
        feats = a.features or {}
        explanation = feats.get("explanation") or {}

        writer.writerow(
            [
                _csv_safe(a.sample_code),
                a.created_at.astimezone(tz).strftime("%Y-%m-%d %H:%M:%S"),
                _csv_safe(a.grade),
                (
                    f"{float(a.confidence) * 100:.2f}"
                    if a.confidence is not None
                    else ""
                ),
                _csv_safe(a.model_version.name if a.model_version else ""),
                feats.get("selected_feature_count") or "",
                _csv_safe(explanation.get("summary")),
            ]
        )

    return buffer.getvalue()


def analysis_dir(analysis_id: uuid.UUID) -> Path:
    return STORAGE_DIR / str(analysis_id)


def to_response(
    a: Analysis,
    model_name: str,
    request: Request,
) -> AnalysisResponse:
    """Membentuk respons analisis."""

    feats = a.features or {}

    images: dict[str, str] = {}

    if a.status == "done":
        for name in (feats.get("images") or {}).keys():
            images[name] = str(
                request.url_for(
                    "get_analysis_image",
                    analysis_id=str(a.id),
                    image_name=name,
                )
            )

    return AnalysisResponse(
        id=a.id,
        status=a.status,
        stage=a.stage,
        progress=a.progress or 0,
        grade=a.grade,
        confidence=(
            float(a.confidence) * 100
            if a.confidence is not None
            else None
        ),
        probabilities=feats.get("probabilities") or {},
        selected_feature_count=feats.get("selected_feature_count") or 0,
        model_version=model_name,
        model_info=feats.get("model_info") or {},
        sample_code=a.sample_code,
        batch_id=a.batch_id,
        error_message=getattr(a, "error_message", None),
        images=images,
        explanation=feats.get("explanation"),
        nearest_distance=feats.get("nearest_distance"),
        created_at=a.created_at,
        finished_at=a.finished_at,
    )


def validate_image(content: bytes) -> str:
    """Memvalidasi gambar dan mengembalikan ekstensi file."""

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
    """Memastikan pengguna Firebase tersedia di PostgreSQL."""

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
    """Menyelaraskan metadata model dengan tabel model_versions."""

    info = get_model_info()

    accuracy = Decimal(str(round(float(info["accuracy"]), 4)))

    model_version = db.query(ModelVersion).filter(
        ModelVersion.name == info["name"]
    ).first()

    if model_version is None:
        model_version = ModelVersion(
            name=info["name"],
            algorithm=info["algorithm"],
            n_features=info["n_features"],
            accuracy_val=accuracy,
            is_active=False,
        )
        db.add(model_version)

    else:
        model_version.algorithm = info["algorithm"]
        model_version.n_features = info["n_features"]
        model_version.accuracy_val = accuracy

    db.flush()

    db.query(ModelVersion).filter(
        ModelVersion.id != model_version.id,
        ModelVersion.is_active.is_(True),
    ).update(
        {"is_active": False},
        synchronize_session=False,
    )

    db.flush()

    model_version.is_active = True
    db.flush()

    return model_version


def run_analysis(analysis_id: uuid.UUID, image_path: str) -> None:
    """
    Menjalankan analisis di latar belakang.
    Menggunakan sesi database baru.
    """

    db = SessionLocal()
    output_dir = analysis_dir(analysis_id)
    keep_files = False

    try:

        def on_stage(stage: str, progress: int) -> None:
            db.query(Analysis).filter(
                Analysis.id == analysis_id
            ).update(
                {"stage": stage, "progress": progress}
            )
            db.commit()

        prediction = predict_rice_image(
            image_path,
            on_stage=on_stage,
            output_dir=str(output_dir),
        )

        analysis = db.query(Analysis).filter(
            Analysis.id == analysis_id
        ).first()

        if analysis is None:
            raise RuntimeError("Data analisis tidak ditemukan.")

        # Menolak citra yang bukan beras.
        if not prediction.get("is_rice", True):
            analysis.status = "failed"
            analysis.stage = "ditolak"
            analysis.error_message = (
                prediction.get("reject_reason")
                or "Citra tidak dikenali sebagai beras."
            )[:500]
            analysis.finished_at = datetime.now(timezone.utc)
            db.commit()
            return

        confidence = prediction.get("confidence")

        confidence_db = (
            Decimal(str(confidence)) / Decimal("100")
            if confidence is not None
            else None
        )

        images = {
            "original": Path(image_path).name,
            **(prediction.get("processed_images") or {}),
        }

        analysis.status = "done"
        analysis.stage = "completed"
        analysis.progress = 100
        analysis.grade = prediction["quality"]
        analysis.confidence = confidence_db
        analysis.image_url = (
            f"analyses/{analysis_id}/{Path(image_path).name}"
        )

        analysis.features = {
            "label_id": prediction.get("label_id"),
            "probabilities": prediction.get("probabilities") or {},
            "selected_feature_count": prediction["selected_feature_count"],
            "images": images,
            "explanation": prediction.get("explanation"),
            "nearest_distance": prediction.get("nearest_distance"),
            "distance_threshold": prediction.get("distance_threshold"),
            "model_info": prediction.get("model_info") or {},
            "feature_values": prediction.get("features") or {},
        }

        analysis.finished_at = datetime.now(timezone.utc)
        db.commit()

        keep_files = True

    except Exception as exc:
        db.rollback()

        analysis = db.query(Analysis).filter(
            Analysis.id == analysis_id
        ).first()

        if analysis is not None:
            analysis.status = "failed"
            analysis.stage = "failed"
            analysis.error_message = str(exc)[:500]
            analysis.finished_at = datetime.now(timezone.utc)
            db.commit()

    finally:
        db.close()

        if not keep_files:
            shutil.rmtree(output_dir, ignore_errors=True)


@router.post(
    "",
    response_model=AnalysisResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_analysis(
    request: Request,
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    sample_code: str | None = Form(default=None),
    batch_id: str | None = Form(default=None),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mengunggah gambar dan membuat tugas analisis."""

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

    analysis_id = uuid.uuid4()
    target_dir = analysis_dir(analysis_id)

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

        target_dir.mkdir(parents=True, exist_ok=True)

        original_path = target_dir / f"original{extension}"
        original_path.write_bytes(content)

        analysis = Analysis(
            id=analysis_id,
            user_uid=user.firebase_uid,
            batch_id=parsed_batch_id,
            model_version_id=model_version.id,
            sample_code=sample_code,
            image_url=f"analyses/{analysis_id}/{original_path.name}",
            status="processing",
            stage="normalisasi",
            progress=0,
        )

        db.add(analysis)
        db.commit()
        db.refresh(analysis)

        background_tasks.add_task(
            run_analysis,
            analysis.id,
            str(original_path),
        )

        return to_response(
            analysis,
            model_version.name,
            request,
        )

    except HTTPException:
        db.rollback()
        shutil.rmtree(target_dir, ignore_errors=True)
        raise

    except Exception as exc:
        db.rollback()
        shutil.rmtree(target_dir, ignore_errors=True)

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Proses analisis gagal: {str(exc)}",
        ) from exc

    finally:
        await image.close()


@router.get(
    "",
    response_model=list[AnalysisResponse],
)
def get_analyses(
    request: Request,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    grade: str | None = Query(default=None),
    q: str | None = Query(default=None, max_length=100),
    status_filter: str | None = Query(default=None, alias="status"),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Mengambil daftar riwayat analisis milik pengguna (terbaru dahulu).

    Filter opsional:
    - grade  : Bagus | Sedang | Kurang Baik
    - q      : pencarian pada kode sampel (tanpa membedakan huruf besar/kecil)
    - status : processing | done | failed | cancelled
    """

    if grade is not None and grade not in VALID_GRADES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Grade harus Bagus, Sedang, atau Kurang Baik.",
        )

    if status_filter is not None and status_filter not in VALID_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Status tidak valid.",
        )

    query = (
        db.query(Analysis)
        .options(joinedload(Analysis.model_version))
        .filter(Analysis.user_uid == current_user["uid"])
    )

    if status_filter:
        query = query.filter(Analysis.status == status_filter)

    if grade:
        query = query.filter(Analysis.grade == grade)

    term = (q or "").strip()

    if term:
        # Karakter khusus LIKE di-escape agar dicari apa adanya.
        escaped = (
            term.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        query = query.filter(
            Analysis.sample_code.ilike(f"%{escaped}%", escape="\\")
        )

    analyses = (
        # id sebagai pembeda urutan agar paginasi stabil.
        query.order_by(Analysis.created_at.desc(), Analysis.id.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )

    return [
        to_response(
            analysis,
            analysis.model_version.name
            if analysis.model_version
            else FALLBACK_MODEL_NAME,
            request,
        )
        for analysis in analyses
    ]


# Harus dideklarasikan sebelum "/{analysis_id}" agar "summary" tidak
# dibaca sebagai UUID.
@router.get(
    "/summary",
    response_model=AnalysisSummaryResponse,
)
def get_analyses_summary(
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Ringkasan riwayat: total keseluruhan dan statistik bulan berjalan."""

    uid = current_user["uid"]

    now = datetime.now(timezone.utc)
    month_start = now.replace(
        day=1, hour=0, minute=0, second=0, microsecond=0
    )

    done = (Analysis.user_uid == uid) & (Analysis.status == "done")

    total = (
        db.query(func.count(Analysis.id)).filter(done).scalar() or 0
    )

    grade_rows = (
        db.query(Analysis.grade, func.count(Analysis.id))
        .filter(done, Analysis.created_at >= month_start)
        .group_by(Analysis.grade)
        .all()
    )

    month_by_grade = {name: 0 for name in VALID_GRADES}

    for grade_name, count in grade_rows:
        if grade_name in month_by_grade:
            month_by_grade[grade_name] = int(count)

    avg_confidence = (
        db.query(func.avg(Analysis.confidence))
        .filter(done, Analysis.created_at >= month_start)
        .scalar()
    )

    return AnalysisSummaryResponse(
        total=int(total),
        month_total=sum(month_by_grade.values()),
        month_avg_confidence=(
            float(avg_confidence) * 100
            if avg_confidence is not None
            else None
        ),
        month_by_grade=month_by_grade,
    )


# Harus dideklarasikan sebelum "/{analysis_id}".
@router.get("/export")
def export_analyses(
    tz_offset: int = Query(
        default=0,
        ge=-840,
        le=840,
        description="Selisih zona waktu pengguna dari UTC, dalam menit.",
    ),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mengunduh seluruh riwayat analisis selesai milik pengguna sebagai CSV."""

    tz = timezone(timedelta(minutes=tz_offset))

    analyses = (
        db.query(Analysis)
        .options(joinedload(Analysis.model_version))
        .filter(
            Analysis.user_uid == current_user["uid"],
            Analysis.status == "done",
        )
        .order_by(Analysis.created_at.asc(), Analysis.id.asc())
        .limit(EXPORT_MAX_ROWS)
        .all()
    )

    if not analyses:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Belum ada analisis untuk diekspor.",
        )

    filename = "riwayat-sarebscanner-semua.csv"
    content = ("\ufeff" + build_analyses_csv(analyses, tz)).encode("utf-8")

    return Response(
        content=content,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )

@router.get(
    "/{analysis_id}",
    response_model=AnalysisResponse,
)
def get_analysis(
    request: Request,
    analysis_id: uuid.UUID,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mengambil status dan hasil satu analisis."""

    analysis = db.query(Analysis).filter(
        Analysis.id == analysis_id,
        Analysis.user_uid == current_user["uid"],
    ).first()

    if analysis is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analisis tidak ditemukan.",
        )

    model_version = db.query(ModelVersion).filter(
        ModelVersion.id == analysis.model_version_id
    ).first()

    return to_response(
        analysis,
        model_version.name if model_version else FALLBACK_MODEL_NAME,
        request,
    )


@router.get(
    "/{analysis_id}/images/{image_name}",
)
def get_analysis_image(
    analysis_id: uuid.UUID,
    image_name: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Mengambil gambar asli atau hasil pengolahan citra."""

    if image_name not in IMAGE_NAMES:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Gambar tidak ditemukan.",
        )

    analysis = db.query(Analysis).filter(
        Analysis.id == analysis_id,
        Analysis.user_uid == current_user["uid"],
    ).first()

    if analysis is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Analisis tidak ditemukan.",
        )

    filename = (
        (analysis.features or {})
        .get("images", {})
        .get(image_name)
    )

    if not filename:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Gambar tidak tersedia.",
        )

    path = analysis_dir(analysis.id) / Path(filename).name

    if not path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Berkas gambar tidak ditemukan di server.",
        )

    media_type = (
        mimetypes.guess_type(path.name)[0]
        or "application/octet-stream"
    )

    return FileResponse(
        path,
        media_type=media_type,
        headers={"Cache-Control": "private, max-age=3600"},
    )
