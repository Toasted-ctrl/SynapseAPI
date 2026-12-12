import uuid
from datetime import datetime

from sqlalchemy import UUID, DateTime, ForeignKey, String, func, text
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class AgentSharingSchema(Base):
    __tablename__ = "agent_sharing"

    agent_id: Mapped[uuid.UUID] = mapped_column(
        UUID,
        ForeignKey("agent_configurations.id", ondelete="CASCADE"),
        primary_key=True,
    )

    owner_user_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("users.id", ondelete="CASCADE")
    )

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), nullable=False, server_default=func.now()
    )

    created_by: Mapped[str] = mapped_column(
        String(100), nullable=False, server_default=text("current_user")
    )
