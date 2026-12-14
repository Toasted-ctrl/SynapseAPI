from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import Date, DateTime, Numeric, String, func
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class CurrencyExchangeRateSchema(Base):
    """One exchange rate per currency pair per UTC day, fetched on that day's
    first request that needs it."""

    __tablename__ = "currency_exchange_rates"

    # UTC date the rate was fetched for; one row per pair per day.
    rate_date: Mapped[date] = mapped_column(Date, primary_key=True)

    base_currency: Mapped[str] = mapped_column(String(3), primary_key=True)

    quote_currency: Mapped[str] = mapped_column(String(3), primary_key=True)

    # Value of one unit of base_currency in quote_currency.
    rate: Mapped[Decimal] = mapped_column(Numeric, nullable=False)

    # Date the source published this rate. Differs from rate_date on weekends
    # and holidays, when the latest published rate is from an earlier day.
    source_date: Mapped[date] = mapped_column(Date, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=False), nullable=False, server_default=func.now()
    )
