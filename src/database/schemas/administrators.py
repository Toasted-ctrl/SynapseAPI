import uuid
from datetime import datetime

from sqlalchemy import UUID, Boolean, DateTime, ForeignKey, String, func, text
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class AdministratorSchema(Base):
    __tablename__ = "administrators"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID,
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )

    is_super_admin: Mapped[bool] = mapped_column(Boolean, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), nullable=False, server_default=func.now()
    )

    created_by: Mapped[str] = mapped_column(
        String(100), nullable=False, server_default=text("current_user")
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    updated_by: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        server_default=text("current_user"),
        onupdate=text("current_user"),
    )
