
from sqlalchemy import (
    Column,
    BigInteger,
    String,
    Integer,
    Numeric,
    Boolean,
    DateTime,
    func
)
from sqlalchemy.orm import relationship

from app.database import Base


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id = Column(
        BigInteger,
        primary_key=True,
        autoincrement=True
    )

    name = Column(
        String(60),
        unique=True,
        nullable=False
    )

    algorithm = Column(
        String(40),
        nullable=False
    )

    n_features = Column(
        Integer,
        nullable=False,
        default=20
    )

    accuracy_val = Column(
        Numeric(5, 4),
        nullable=True
    )

    is_active = Column(
        Boolean,
        nullable=False,
        default=False
    )

    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now()
    )

    # Relasi ke analyses
    analyses = relationship(
        "Analysis",
        back_populates="model_version"
    )
