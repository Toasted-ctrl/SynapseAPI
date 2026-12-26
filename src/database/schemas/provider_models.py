import uuid
from datetime import datetime

from sqlalchemy import (
    UUID,
    Boolean,
    DateTime,
    FetchedValue,
    ForeignKey,
    String,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from .audit import attach_update_audit_trigger
from .base import Base


class ProviderModelSchema(Base):
    __tablename__ = "provider_models"
    __table_args__ = (
        UniqueConstraint(
            "provider_id", "model_id", name="uq_provider_models_provider_model"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, default=lambda: uuid.uuid4()
    )

    # RESTRICT: a Provider with models can't be deleted, only disabled.
    provider_id: Mapped[uuid.UUID] = mapped_column(
        UUID,
        ForeignKey("provider_records.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )

    expertise: Mapped[str] = mapped_column(String(50), nullable=False)

    name: Mapped[str] = mapped_column(String(255), nullable=False)

    model_id: Mapped[str] = mapped_column(String(255), nullable=False)

    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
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


attach_update_audit_trigger(ProviderModelSchema.__table__)
