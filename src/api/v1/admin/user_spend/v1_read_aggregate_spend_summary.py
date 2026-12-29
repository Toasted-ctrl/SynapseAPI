from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from database.session import get_db_session
from database.user_usage import select_total_spend, select_total_transcription_spend

from ...helpers import SpendPeriod, resolve_period
from .helpers import summarise_model_usage, summarise_transcription_usage
from .models import AggregateSpendSummaryRead

router = APIRouter()


@router.get(
    "/admin/user-spend/aggregate/summary",
    tags=["Admin / User Spend"],
    description="Returns aggregated spend, token usage and transcription usage "
    "across all Users, broken down by ProviderModel and by transcription model, for "
    "the indicated period. "
    "Requires Admin permissions.",
    response_model=AggregateSpendSummaryRead,
    dependencies=[Depends(authorize_admin)],
)
async def admin_get_aggregate_spend_summary(
    period: SpendPeriod = SpendPeriod.CURRENT_MONTH,
    session: AsyncSession = Depends(get_db_session),
) -> AggregateSpendSummaryRead:
    from_date, to_date = resolve_period(period)
    usage = await select_total_spend(
        session=session, from_date=from_date, to_date=to_date
    )
    transcription_usage = await select_total_transcription_spend(
        session=session, from_date=from_date, to_date=to_date
    )
    models, model_spend_usd, total_token_count = summarise_model_usage(usage)
    transcriptions, transcription_spend_usd, transcription_seconds = (
        summarise_transcription_usage(transcription_usage)
    )
    return AggregateSpendSummaryRead(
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
