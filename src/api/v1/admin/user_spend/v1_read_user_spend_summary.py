from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from database.session import get_db_session
from database.user import UserNotFoundError, select_user_person_record_by_user_id
from database.user_usage import (
    select_total_spend,
    select_total_transcription_spend,
    select_user_spend_limit_by_user_id,
)

from ...helpers import SpendPeriod, resolve_period
from .helpers import summarise_model_usage, summarise_transcription_usage
from .models import SpendLimitRead, UserSpendSummaryRead

router = APIRouter()


@router.get(
    "/admin/user-spend/user/{user_id}/summary",
    tags=["Admin / User Spend"],
    description="Returns a User's spend, token usage and transcription usage, broken "
    "down by ProviderModel and by transcription model, for the indicated period, "
    "together with their current spend "
    "limit. If no limit is configured, a restricted limit of $0 (has_limit=True) "
    "is returned. Requires Admin permissions.",
    response_model=UserSpendSummaryRead,
    dependencies=[Depends(authorize_admin)],
    responses={status.HTTP_404_NOT_FOUND: {"description": "User does not exist."}},
)
async def admin_get_user_spend_summary(
    user_id: UUID,
    period: SpendPeriod = SpendPeriod.CURRENT_MONTH,
    session: AsyncSession = Depends(get_db_session),
) -> UserSpendSummaryRead:
    try:
        await select_user_person_record_by_user_id(session=session, user_id=user_id)
    except UserNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    limit = await select_user_spend_limit_by_user_id(session=session, user_id=user_id)
    from_date, to_date = resolve_period(period)
    usage = await select_total_spend(
        session=session, from_date=from_date, to_date=to_date, user_id=user_id
    )
    transcription_usage = await select_total_transcription_spend(
        session=session, from_date=from_date, to_date=to_date, user_id=user_id
    )
    models, model_spend_usd, total_token_count = summarise_model_usage(usage)
    transcriptions, transcription_spend_usd, transcription_seconds = (
        summarise_transcription_usage(transcription_usage)
    )
    return UserSpendSummaryRead(
        user_id=user_id,
        limit=SpendLimitRead(
            spend_limit_usd=limit.spend_limit_usd, has_limit=limit.has_limit
        ),
        from_date=from_date,
        to_date=to_date,
        period=period,
        total_spend_usd=model_spend_usd + transcription_spend_usd,
        token_spend_usd=model_spend_usd,
        total_token_count=total_token_count,
        transcription_duration_seconds=transcription_seconds,
        transcription_spend_usd=transcription_spend_usd,
        models=models,
        transcriptions=transcriptions,
    )
