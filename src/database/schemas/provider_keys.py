import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import UUID, DateTime, FetchedValue, ForeignKey, String, func, text
from sqlalchemy.orm import Mapped, mapped_column

from .audit import attach_update_audit_trigger
from .base import Base


class ProviderKeySchema(Base):
    __tablename__ = "provider_keys"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, default=lambda: uuid.uuid4()
    )

    provider_id: Mapped[uuid.UUID] = mapped_column(UUID, nullable=False, unique=False)

    encrypted_api_key: Mapped[str] = mapped_column(
        String(500), nullable=False, unique=True
    )

    api_key_short: Mapped[str] = mapped_column(String(10), nullable=False, unique=False)

    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        default=lambda: datetime.now(UTC).replace(tzinfo=None) + timedelta(days=30),
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), nullable=False, server_default=func.now()
    )

    # No foreign key: keeps the creating Admin's ID after that Admin is deleted.
    # NULL for models added by the system (e.g. init scripts) or directly in the
    # database.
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


attach_update_audit_trigger(ProviderKeySchema.__table__)
