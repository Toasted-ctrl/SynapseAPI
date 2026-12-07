import uuid
from datetime import datetime

from sqlalchemy import (
    UUID,
    Boolean,
    CheckConstraint,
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

# TODO: We somehow need to limit access to the MCPs. Admins should be able to
# enable or disable MCP access for specific Users.


class MCPSchema(Base):
    __tablename__ = "mcp_servers"
    __table_args__ = (
        UniqueConstraint("name", name="uq_mcp_servers_name"),
        # Must match the transports tools.mcp_tools.url_connection can connect with.
        CheckConstraint(
            "transport IN ('streamable_http', 'sse', 'websocket')",
            name="check_mcp_servers_transport",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, default=lambda: uuid.uuid4()
    )

    name: Mapped[str] = mapped_column(String(255), nullable=False)

    url: Mapped[str] = mapped_column(String(255), nullable=False)

    transport: Mapped[str] = mapped_column(String(20), nullable=False)

    # Disabled MCPs are hidden from Users, can't be added to agents, and are
    # skipped when loading an existing agent's tools.
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    created_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID,
        ForeignKey("administrators.user_id", ondelete="SET NULL"),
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
    # Admin given to database.audit.set_audit_admin. NULL for system changes or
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


attach_update_audit_trigger(MCPSchema.__table__)
