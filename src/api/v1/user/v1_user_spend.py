from datetime import UTC, datetime
from enum import StrEnum

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from auth.user import authenticate_user
from core.logging import get_logger
from database.session import get_db_session
from database.user import UserIdentity
from database.user_usage import (
    select_user_spend_limit_by_user_id,
    select_user_spend_within_period,
)

from .models import UserSpendLimitRead, UserSpendRead, UserSpendUsageRead

log = get_logger()


router = APIRouter()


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


@router.get(
    "/user/me/spend",
    tags=["User"],
    description="Returns the User's spend for the indicated period.",
    response_model=UserSpendRead,
)
async def get_my_spend(
    period: SpendPeriod = SpendPeriod.CURRENT_MONTH,
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> UserSpendRead:
    limit = await select_user_spend_limit_by_user_id(session=session, user_id=user.id)
    from_date, to_date = resolve_period(period)
    usage = await select_user_spend_within_period(
        session=session, user_id=user.id, from_date=from_date, to_date=to_date
    )
    return UserSpendRead(
        user_id=user.id,
        limit=UserSpendLimitRead(
            spend_limit_usd=limit.spend_limit_usd, has_limit=limit.has_limit
        ),
        usage=UserSpendUsageRead(
            from_date=usage.from_date,
            to_date=usage.to_date,
            period=period,
            total_spend_usd=usage.total_spend_usd,
            input_token_count=usage.input_token_count,
            cache_read_token_count=usage.cache_read_token_count,
            output_token_count=usage.output_token_count,
            total_token_count=usage.total_token_count,
        ),
    )
