from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation

import httpx
from sqlalchemy import Select, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .schemas.currency_exchange_rates import CurrencyExchangeRateSchema

log = get_logger()

_FRANKFURTER_RATE_URL = "https://api.frankfurter.dev/v2/rate/{base}/{quote}"


class ExchangeRateUnavailableError(LookupError):
    """Raised when no exchange rate can be fetched or found in the database."""


def _rate_query(rate_date: date, base: str, quote: str) -> Select[tuple[Decimal]]:
    return select(CurrencyExchangeRateSchema.rate).where(
        CurrencyExchangeRateSchema.rate_date == rate_date,
        CurrencyExchangeRateSchema.base_currency == base,
        CurrencyExchangeRateSchema.quote_currency == quote,
    )


async def _select_latest_rate(
    session: AsyncSession, base: str, quote: str
) -> tuple[Decimal, date] | None:
    row = (
        await session.execute(
            select(
                CurrencyExchangeRateSchema.rate, CurrencyExchangeRateSchema.rate_date
            )
            .where(
                CurrencyExchangeRateSchema.base_currency == base,
                CurrencyExchangeRateSchema.quote_currency == quote,
            )
            .order_by(CurrencyExchangeRateSchema.rate_date.desc())
            .limit(1)
        )
    ).one_or_none()
    return (row.rate, row.rate_date) if row else None


async def _fetch_rate(base: str, quote: str) -> tuple[Decimal, date]:
    """Fetches the latest published rate and its publication date from Frankfurter."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(
            _FRANKFURTER_RATE_URL.format(base=base.lower(), quote=quote.lower())
        )
        response.raise_for_status()
    body = response.json()
    return Decimal(str(body["rate"])), date.fromisoformat(body["date"])


async def select_exchange_rate(
    session: AsyncSession, base_currency: str, quote_currency: str
) -> Decimal:
    """Returns the value of one base_currency in quote_currency for today (UTC).

    The first call of the day for a currency pair fetches the latest rate from
    Frankfurter and stores it; later calls that day read the stored rate.

    If the fetch fails, the most recent stored rate from an earlier day is
    returned and nothing is stored, so the next call tries to fetch again.

    Args:
        session: Async database session. The insert is flushed but not
            committed; committing is the caller's responsibility.
        base_currency: ISO 4217 code of the currency being converted from (e.g. "EUR").
        quote_currency: ISO 4217 code of the currency being converted to (e.g. "USD").

    Raises:
        ExchangeRateUnavailableError: If fetching today's rate fails and no
            earlier rate is stored for the pair.
    """
    base, quote = base_currency.upper(), quote_currency.upper()
    today = datetime.now(UTC).date()

    rate = (await session.execute(_rate_query(today, base, quote))).scalar_one_or_none()
    if rate is not None:
        return rate

    try:
        rate, source_date = await _fetch_rate(base, quote)
    except (httpx.HTTPError, KeyError, TypeError, ValueError, InvalidOperation) as e:
        latest = await _select_latest_rate(session, base, quote)
        if latest is None:
            raise ExchangeRateUnavailableError(
                f"Could not fetch the {base}/{quote} exchange rate and no earlier "
                f"rate is stored: {e!r}"
            ) from e
        fallback_rate, fallback_date = latest
        log.warning(
            f"Could not fetch the {base}/{quote} exchange rate ({e!r}). Using the "
            f"rate stored for {fallback_date} ({fallback_rate}); the next request "
            f"will try again."
        )
        return fallback_rate

    # Another request may have stored today's rate while this one was fetching;
    # keep whichever row landed first so every request today uses the same rate.
    await session.execute(
        insert(CurrencyExchangeRateSchema)
        .values(
            rate_date=today,
            base_currency=base,
            quote_currency=quote,
            rate=rate,
            source_date=source_date,
        )
        .on_conflict_do_nothing(
            index_elements=["rate_date", "base_currency", "quote_currency"]
        )
    )
    # The insert above guarantees a row for today exists, either this one or
    # the one that won the race.
    stored_rate = (await session.execute(_rate_query(today, base, quote))).scalar_one()
    log.info(
        f"Stored {base}/{quote} exchange rate for {today}: {stored_rate} "
        f"(published {source_date})."
    )
    return stored_rate
