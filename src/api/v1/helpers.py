from datetime import UTC, datetime
from enum import StrEnum


class SpendPeriod(StrEnum):
    CURRENT_MONTH = "current_month"
    LAST_MONTH = "last_month"


def _month_start(year: int, month: int) -> datetime:
    """Returns 00:00 UTC on the 1st of the given month, rolling month
    overflow/underflow into the year (e.g. month=0 -> December of year-1)."""
    year += (month - 1) // 12
    month = (month - 1) % 12 + 1
    return datetime(year, month, 1, tzinfo=UTC)


def resolve_period(period: SpendPeriod) -> tuple[datetime, datetime]:
    """Converts a SpendPeriod into a half-open [from_date, to_date) UTC range."""
    now = datetime.now(UTC)
    offset = {SpendPeriod.CURRENT_MONTH: 0, SpendPeriod.LAST_MONTH: -1}[period]
    from_date = _month_start(now.year, now.month + offset)
    to_date = _month_start(now.year, now.month + offset + 1)
    return from_date, to_date
