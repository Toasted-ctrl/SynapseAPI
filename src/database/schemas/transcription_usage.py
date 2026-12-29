import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    UUID,
    DateTime,
    ForeignKey,
    Numeric,
    String,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class TranscriptionUsageSchema(Base):
    __tablename__ = "transcription_usage"

    # Append-only record: rows are inserted by the system when a transcription
    # completes and are never updated or deleted by an Admin.
    transcription_id: Mapped[uuid.UUID] = mapped_column(UUID, primary_key=True)

    # No foreign key, as in message_run_usage: spend stays countable after the User
    # and their transcription records are deleted.
    user_id: Mapped[uuid.UUID] = mapped_column(UUID, nullable=False)

    # RESTRICT: a Provider with transcription usage can't be deleted, only disabled,
    # so spend can always be traced to its Provider.
    provider_id: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("provider_records.id", ondelete="RESTRICT"), nullable=False
    )

    model_id: Mapped[str] = mapped_column(String(255), nullable=False)

    duration_seconds: Mapped[Decimal] = mapped_column(Numeric, nullable=False)

    # Price per minute in pricing_currency_code, as set when the transcription ran.
    cost_per_minute: Mapped[Decimal] = mapped_column(Numeric, nullable=False)

    # Cost of this transcription in USD: duration_seconds / 60 * cost_per_minute
    # * exchange_rate_usd.
    transcription_cost_usd: Mapped[Decimal] = mapped_column(Numeric, nullable=False)

    # Currency the per-minute price was set in (e.g. "EUR").
    pricing_currency_code: Mapped[str] = mapped_column(String(5), nullable=False)

    # USD value of one unit of pricing_currency_code used for this transcription's
    # cost; 1 when the pricing was already in USD.
    exchange_rate_usd: Mapped[Decimal] = mapped_column(Numeric, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    created_by_role: Mapped[str] = mapped_column(
        String(100), nullable=False, server_default=text("current_user")
    )
