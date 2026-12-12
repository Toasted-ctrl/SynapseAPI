import uuid
from datetime import datetime

from sqlalchemy import UUID, DateTime, String, func, text
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class MessageRunContentSchema(Base):
    __tablename__ = "message_run_content"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, server_default=func.gen_random_uuid()
    )

    thread_id: Mapped[uuid.UUID] = mapped_column(UUID, nullable=False)

    user_id: Mapped[uuid.UUID] = mapped_column(UUID, nullable=False)

    created_by_role: Mapped[str] = mapped_column(
        String(255), nullable=False, server_default=text("current_user")
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
