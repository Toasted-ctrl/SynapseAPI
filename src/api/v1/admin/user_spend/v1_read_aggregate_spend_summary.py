from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from database.session import get_db_session
from database.user_usage import select_total_spend

from ...helpers import SpendPeriod, resolve_period
from .helpers import summarise_model_usage
from .models import AggregateSpendSummaryRead

router = APIRouter()


@router.get(
    "/admin/user-spend/aggregate/summary",
    tags=["Admin / User Spend"],
    description="Returns aggregated spend and token usage across all Users, "
    "broken down by ProviderModel, for the indicated period. "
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
    models, total_spend_usd, total_token_count = summarise_model_usage(usage)
    return AggregateSpendSummaryRead(
        from_date=from_date,
        to_date=to_date,
        period=period,
        total_spend_usd=total_spend_usd,
        total_token_count=total_token_count,
        models=models,
    )
