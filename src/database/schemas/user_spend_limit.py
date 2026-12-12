import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    UUID,
    Boolean,
    DateTime,
    FetchedValue,
    ForeignKey,
    Numeric,
    String,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from .audit import attach_update_audit_trigger
from .base import Base


class UserSpendLimitSchema(Base):
    __tablename__ = "user_spend_limits"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID,
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True,
    )

    has_limit: Mapped[bool] = mapped_column(Boolean, nullable=False)

    spend_limit_usd: Mapped[Decimal] = mapped_column(Numeric, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), nullable=False, server_default=func.now()
    )

    created_by: Mapped[uuid.UUID | None] = mapped_column(UUID, nullable=True)

    created_by_role: Mapped[str] = mapped_column(
        String(100), nullable=False, server_default=text("current_user")
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
        server_onupdate=FetchedValue(),
    )

    updated_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID,
        ForeignKey("administrators.user_id", ondelete="SET NULL"),
        nullable=True,
        server_onupdate=FetchedValue(),
    )

    updated_by_role: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        server_default=text("current_user"),
        server_onupdate=FetchedValue(),
    )


attach_update_audit_trigger(UserSpendLimitSchema.__table__)
