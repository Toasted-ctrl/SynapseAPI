import uuid
from datetime import datetime

from sqlalchemy import (
    UUID,
    CheckConstraint,
    DateTime,
    Integer,
    String,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class VectorStoreSchema(Base):
    __tablename__ = "vector_store_settings"
    __table_args__ = (
        UniqueConstraint(
            "vendor", "base_url", name="uq_vector_store_settings_vendor_base_url"
        ),
        # Must match the vendors in vs.get_vs.VectorStore.
        CheckConstraint(
            "vendor IN ('qdrant')", name="check_vector_store_settings_vendor"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, default=lambda: uuid.uuid4()
    )

    encrypted_api_key: Mapped[str | None] = mapped_column(
        String(500), nullable=True, unique=True
    )

    vendor: Mapped[str] = mapped_column(String(50), nullable=False)

    base_url: Mapped[str] = mapped_column(String(255), nullable=False)

    port: Mapped[int | None] = mapped_column(Integer, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    created_by_role: Mapped[str] = mapped_column(
        String(100), nullable=False, server_default=text("current_user")
    )
