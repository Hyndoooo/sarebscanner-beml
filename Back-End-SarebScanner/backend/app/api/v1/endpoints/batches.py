import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.api.v1.endpoints.analyses import (
    FALLBACK_MODEL_NAME,
    AnalysisResponse,
    synchronize_user,
    to_response,
)
from app.core.security import get_current_user
from app.database import get_db
from app.models import Analysis, Batch, ModelVersion


router = APIRouter()

WIB = timezone(timedelta(hours=7))
GRADES = ("Bagus", "Sedang", "Kurang Baik")


# ----------------------------------------------------------------------
# Skema
# ----------------------------------------------------------------------

class BatchCreate(BaseModel):
    name: str | None = Field(default=None, max_length=100)


class BatchSummary(BaseModel):
    total: int = 0
    processing: int = 0
    done: int = 0
    failed: int = 0
    cancelled: int = 0
    by_grade: dict[str, int] = Field(
        default_factory=lambda: {g: 0 for g in GRADES}
    )
    avg_confidence: float | None = None     # persen, dari analisis selesai
    finished: bool = False                  # tidak ada lagi yang berjalan


class BatchResponse(BaseModel):
    id: uuid.UUID
    name: str
    created_at: datetime
    summary: BatchSummary


class BatchDetailResponse(BatchResponse):
    items: list[AnalysisResponse]


class BatchListResponse(BaseModel):
    items: list[BatchResponse]
    total: int
    page: int
    page_size: int
    has_more: bool


# ----------------------------------------------------------------------
# Fungsi bantu
# ----------------------------------------------------------------------

def build_summaries(
    db: Session,
    batch_ids: list[uuid.UUID],
) -> dict[uuid.UUID, BatchSummary]:
    """Ringkasan banyak batch sekaligus dengan satu query."""

    result = {bid: BatchSummary() for bid in batch_ids}

    if not batch_ids:
        return result

    rows = (
        db.query(
            Analysis.batch_id,
            Analysis.status,
            Analysis.grade,
            func.count(Analysis.id),
            func.sum(Analysis.confidence),
        )
        .filter(Analysis.batch_id.in_(batch_ids))
        .group_by(Analysis.batch_id, Analysis.status, Analysis.grade)
        .all()
    )

    conf_sum: dict[uuid.UUID, float] = {bid: 0.0 for bid in batch_ids}

    for batch_id, st, grade, count, confidence_sum in rows:
        s = result[batch_id]
        count = int(count)
        s.total += count

        if st == "done":
            s.done += count
            conf_sum[batch_id] += float(confidence_sum or 0)
            if grade in s.by_grade:
                s.by_grade[grade] += count
        elif st == "failed":
            s.failed += count
        elif st == "cancelled":
            s.cancelled += count
        else:
            s.processing += count

    for bid, s in result.items():
        s.finished = s.total > 0 and s.processing == 0
        if s.done:
            s.avg_confidence = round(conf_sum[bid] / s.done * 100, 2)

    return result


def get_owned_batch(db: Session, batch_id: uuid.UUID, uid: str) -> Batch:
    batch = db.query(Batch).filter(
        Batch.id == batch_id,
        Batch.user_uid == uid,
    ).first()

    if batch is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Batch tidak ditemukan.",
        )

    return batch


# ----------------------------------------------------------------------
# Endpoint
# ----------------------------------------------------------------------

@router.post(
    "",
    response_model=BatchResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_batch(
    body: BatchCreate,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Membuat satu lot (batch). Sampel dikirim lewat POST /analyses
    dengan field batch_id berisi id batch ini.
    """

    user = synchronize_user(db, current_user)

    name = (body.name or "").strip()
    if not name:
        name = "Batch " + datetime.now(WIB).strftime("%d/%m/%Y %H:%M")

    batch = Batch(user_uid=user.firebase_uid, name=name[:100])
    db.add(batch)
    db.commit()
    db.refresh(batch)

    return BatchResponse(
        id=batch.id,
        name=batch.name,
        created_at=batch.created_at,
        summary=BatchSummary(),
    )


@router.get("", response_model=BatchListResponse)
def list_batches(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=50),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Daftar batch milik pengguna, terbaru lebih dulu."""

    query = db.query(Batch).filter(Batch.user_uid == current_user["uid"])

    total = query.count()

    batches = (
        query.order_by(Batch.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    summaries = build_summaries(db, [b.id for b in batches])

    return BatchListResponse(
        items=[
            BatchResponse(
                id=b.id,
                name=b.name,
                created_at=b.created_at,
                summary=summaries[b.id],
            )
            for b in batches
        ],
        total=total,
        page=page,
        page_size=page_size,
        has_more=page * page_size < total,
    )


@router.get("/{batch_id}", response_model=BatchDetailResponse)
def get_batch(
    request: Request,
    batch_id: uuid.UUID,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Rincian batch: ringkasan dan seluruh sampelnya."""

    batch = get_owned_batch(db, batch_id, current_user["uid"])

    analyses = (
        db.query(Analysis)
        .filter(
            Analysis.batch_id == batch.id,
            Analysis.user_uid == current_user["uid"],
        )
        .order_by(Analysis.created_at.asc())
        .all()
    )

    model_names = {
        m.id: m.name
        for m in db.query(ModelVersion).filter(
            ModelVersion.id.in_({a.model_version_id for a in analyses})
        )
    } if analyses else {}

    return BatchDetailResponse(
        id=batch.id,
        name=batch.name,
        created_at=batch.created_at,
        summary=build_summaries(db, [batch.id])[batch.id],
        items=[
            to_response(
                a,
                model_names.get(a.model_version_id, FALLBACK_MODEL_NAME),
                request,
            )
            for a in analyses
        ],
    )
