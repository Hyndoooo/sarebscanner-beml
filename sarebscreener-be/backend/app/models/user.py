
from sqlalchemy import Column, String, Text, DateTime, func
from sqlalchemy.orm import relationship

from app.database import Base


class User(Base):
    __tablename__ = "users"

    firebase_uid = Column(String(128), primary_key=True)

    full_name = Column(String(100), nullable=False)

    email = Column(String(255), unique=True, nullable=False)

    photo_url = Column(Text, nullable=True)

    auth_provider = Column(
        String(30),
        nullable=False,
        default="google"
    )

    created_at = Column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now()
    )

    last_login_at = Column(
        DateTime(timezone=True),
        nullable=True
    )

    # Relasi ke batches
    batches = relationship(
        "Batch",
        back_populates="user",
        cascade="all, delete",
        passive_deletes=True
    )

    # Relasi ke analyses
    analyses = relationship(
        "Analysis",
        back_populates="user",
        cascade="all, delete",
        passive_deletes=True
    )
