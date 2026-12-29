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

from ..helpers import SpendPeriod, resolve_period
from .models import UserSpendLimitRead, UserSpendRead, UserSpendUsageRead

log = get_logger()


router = APIRouter()


@router.get(
    "/user/me/spend",
    tags=["User"],
    description="Returns the User's spend for the indicated period. "
    "total_spend_usd is token_spend_usd plus transcription_spend_usd.",
    response_model=UserSpendRead,
)
async def get_my_spend(
    period: SpendPeriod = SpendPeriod.CURRENT_MONTH,
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> UserSpendRead:
    limit = await select_user_spend_limit_by_user_id(
        session=session, user_id=user.user_id
    )
    from_date, to_date = resolve_period(period)
    usage = await select_user_spend_within_period(
        session=session, user_id=user.user_id, from_date=from_date, to_date=to_date
    )
    return UserSpendRead(
        user_id=user.user_id,
        limit=UserSpendLimitRead(
            spend_limit_usd=limit.spend_limit_usd, has_limit=limit.has_limit
        ),
        usage=UserSpendUsageRead(
            from_date=usage.from_date,
            to_date=usage.to_date,
            period=period,
            total_spend_usd=usage.total_spend_usd,
            token_spend_usd=usage.token_spend_usd,
            input_token_count=usage.input_token_count,
            cache_read_token_count=usage.cache_read_token_count,
            output_token_count=usage.output_token_count,
            total_token_count=usage.total_token_count,
            transcription_duration_seconds=usage.transcription_duration_seconds,
            transcription_spend_usd=usage.transcription_spend_usd,
        ),
    )
