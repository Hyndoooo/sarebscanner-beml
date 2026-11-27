
import uuid

from sqlalchemy import (
    Column,
    String,
    Text,
    SmallInteger,
    BigInteger,
    Numeric,
    DateTime,
    ForeignKey,
    CheckConstraint,
    func
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import relationship

from app.database import Base


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        server_default=func.gen_random_uuid()
    )

    user_uid = Column(
        String(128),
        ForeignKey("users.firebase_uid", ondelete="CASCADE"),
        nullable=False
    )

    batch_id = Column(
        UUID(as_uuid=True),
        ForeignKey("batches.id", ondelete="SET NULL"),
        nullable=True
    )

    model_version_id = Column(
        BigInteger,
        ForeignKey("model_versions.id", ondelete="RESTRICT"),
        nullable=False
    )

    sample_code = Column(String(100), nullable=True)

    image_url = Column(Text, nullable=True)

    status = Column(
        String(20),
        nullable=False,
        default="processing"
    )

    stage = Column(String(60), nullable=True)

    progress = Column(
        SmallInteger,
        nullable=False,
        default=0
    )

    grade = Column(String(30), nullable=True)

    whole_pct = Column(Numeric(5, 2), nullable=True)

    broken_pct = Column(Numeric(5, 2), nullable=True)

    defect_pct = Column(Numeric(5, 2), nullable=True)

    confidence = Column(Numeric(6, 5), nullable=True)

    consistency = Column(String(40), nullable=True)

    narrative = Column(Text, nullable=True)

    narrative_source = Column(String(30), nullable=True)

    features = Column(JSONB, nullable=True)

    error_message = Column(Text, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now()
    )

    finished_at = Column(
        DateTime(timezone=True),
        nullable=True
    )

    # Relasi ke user
    user = relationship(
        "User",
        back_populates="analyses"
    )

    # Relasi ke batch
    batch = relationship(
        "Batch",
        back_populates="analyses"
    )

    # Relasi ke versi model
    model_version = relationship(
        "ModelVersion",
        back_populates="analyses"
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('processing', 'done', 'failed', 'cancelled')",
            name="ck_analyses_status"
        ),
        CheckConstraint(
            "progress BETWEEN 0 AND 100",
            name="ck_analyses_progress"
        ),
        CheckConstraint(
            "grade IS NULL OR grade IN ('Bagus', 'Sedang', 'Kurang Baik')",
            name="ck_analyses_grade"
        ),
    )
