import uuid
from datetime import datetime

from sqlalchemy import UUID, Boolean, DateTime, String, false, func, text
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class ProviderSchema(Base):
    __tablename__ = "provider_records"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID, primary_key=True, default=lambda: uuid.uuid4()
    )

    name: Mapped[str] = mapped_column(String(50), nullable=False, unique=True)

    base_url: Mapped[str] = mapped_column(String(100), nullable=False, unique=True)

    langchain_con: Mapped[str] = mapped_column(String(50), nullable=False, unique=False)

    host: Mapped[str] = mapped_column(String(30), nullable=True, unique=False)

    mac_address: Mapped[str] = mapped_column(String(30), nullable=True, unique=True)

    internal: Mapped[bool] = mapped_column(Boolean, nullable=False)

    requires_api_key: Mapped[bool] = mapped_column(Boolean, nullable=False)

    # Send ChatOpenAI requests to /v1/responses instead of /v1/chat/completions.
    # Only for Providers that implement the Responses API (OpenAI itself).
    use_responses_api: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=false()
    )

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
