import uuid
from datetime import datetime

from sqlalchemy import UUID, DateTime, String, UniqueConstraint, func, text
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class UserDocumentSchema(Base):
    __tablename__ = "user_documents"
    __table_args__ = (
        UniqueConstraint(
            "name", "scope", "user_id", name="uq_user_documents_name_scope_user"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, default=lambda: uuid.uuid4()
    )

    name: Mapped[str] = mapped_column(String(255), nullable=False)

    scope: Mapped[str] = mapped_column(String(255), nullable=False)

    user_id: Mapped[str] = mapped_column(UUID, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    created_by_role: Mapped[str] = mapped_column(
        String(255), nullable=False, server_default=text("current_user")
    )
