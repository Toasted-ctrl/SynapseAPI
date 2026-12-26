import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    UUID,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    String,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class MessageRunUsageSchema(Base):
    __tablename__ = "message_run_usage"

    run_id: Mapped[uuid.UUID] = mapped_column(UUID, primary_key=True)

    thread_id: Mapped[uuid.UUID] = mapped_column(UUID, nullable=False)

    user_id: Mapped[uuid.UUID] = mapped_column(UUID, nullable=False)

    # RESTRICT: a model with usage can't be deleted, only disabled, so spend can always
    # be traced to its model and Provider.
    model_uuid: Mapped[uuid.UUID] = mapped_column(
        UUID, ForeignKey("provider_models.id", ondelete="RESTRICT"), nullable=False
    )

    input_token_count: Mapped[int] = mapped_column(Integer, nullable=True)

    cache_read_token_count: Mapped[int] = mapped_column(Integer, nullable=True)

    output_token_count: Mapped[int] = mapped_column(Integer, nullable=True)

    input_token_cost_usd: Mapped[Decimal] = mapped_column(Numeric, nullable=False)

    cache_read_token_cost_usd: Mapped[Decimal] = mapped_column(Numeric, nullable=False)

    output_token_cost_usd: Mapped[Decimal] = mapped_column(Numeric, nullable=False)

    total_cost_usd: Mapped[Decimal] = mapped_column(Numeric, nullable=False)

    # Currency the model's per-million-token prices were set in (e.g. "EUR").
    pricing_currency_code: Mapped[str] = mapped_column(String(5), nullable=False)

    # USD value of one unit of pricing_currency_code used for this run's costs;
    # 1 when the pricing was already in USD.
    exchange_rate_usd: Mapped[Decimal] = mapped_column(Numeric, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    created_by_role: Mapped[str] = mapped_column(
        String(255), nullable=False, server_default=text("current_user")
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
        server_onupdate=func.now(),
    )

    updated_by_role: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        server_default=text("current_user"),
        server_onupdate=text("current_user"),
    )
