import uuid
from datetime import datetime

from sqlalchemy import (
    UUID,
    Boolean,
    DateTime,
    FetchedValue,
    ForeignKey,
    String,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from .audit import attach_update_audit_trigger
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
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    created_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID,
        nullable=True,
    )

    created_by_role: Mapped[str] = mapped_column(
        String(100), nullable=False, server_default=text("current_user")
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        server_onupdate=FetchedValue(),
    )

    # Set on insert by the service layer; on update by the audit trigger, from the
    # Admin given to database._audit.set_audit_admin. NULL for system changes or
    # changes made directly in the database.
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


attach_update_audit_trigger(AdministratorSchema.__table__)
