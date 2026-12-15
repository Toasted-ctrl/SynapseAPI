from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .currency_conversion import select_exchange_rate
from .provider_model_pricing import (
    ModelPricingRecord,
    select_model_pricing_by_model_uuid,
)
from .schemas.message_run_usage import MessageRunUsageSchema

log = get_logger()


PPM = Decimal(1_000_000)


def _cost_usd(
    token_count: int, rate_per_million: Decimal | None, usd_per_unit: Decimal
) -> Decimal:
    """Cost of token_count tokens in USD, given a per-million price in the
    pricing currency and the USD value of one unit of that currency."""
    if not rate_per_million:
        return Decimal(0)
    return (Decimal(token_count) * rate_per_million * usd_per_unit) / PPM


@dataclass(frozen=True)
class ModelUsageRecord:
    input_token_cost_usd: Decimal
    cache_read_token_cost_usd: Decimal
    output_token_cost_usd: Decimal
    total_cost_usd: Decimal
    pricing_currency_code: str
    exchange_rate_usd: Decimal


async def insert_message_run_usage(
    session: AsyncSession,
    input_token_count: int,
    cache_read_token_count: int,
    output_token_count: int,
    run_id: UUID,
    thread_id: UUID,
    user_id: UUID,
    model_uuid: UUID,
) -> ModelUsageRecord:
    pricing: ModelPricingRecord = await select_model_pricing_by_model_uuid(
        session=session, model_uuid=model_uuid
    )
    currency_code = pricing.currency_code.upper()
    usd_per_unit = (
        Decimal(1)
        if currency_code == "USD"
        else await select_exchange_rate(
            session=session, base_currency=currency_code, quote_currency="USD"
        )
    )
    input_token_cost_usd = _cost_usd(
        input_token_count, pricing.input_m_tok, usd_per_unit
    )
    cache_read_token_cost_usd = _cost_usd(
        cache_read_token_count, pricing.cache_read_m_tok, usd_per_unit
    )
    output_token_cost_usd = _cost_usd(
        output_token_count, pricing.output_m_tok, usd_per_unit
    )
    total_cost_usd = (
        input_token_cost_usd + cache_read_token_cost_usd + output_token_cost_usd
    )
    c = MessageRunUsageSchema(
        run_id=run_id,
        thread_id=thread_id,
        user_id=user_id,
        model_uuid=model_uuid,
        input_token_count=input_token_count,
        cache_read_token_count=cache_read_token_count,
        output_token_count=output_token_count,
        input_token_cost_usd=input_token_cost_usd,
        cache_read_token_cost_usd=cache_read_token_cost_usd,
        output_token_cost_usd=output_token_cost_usd,
        total_cost_usd=total_cost_usd,
        pricing_currency_code=currency_code,
        exchange_rate_usd=usd_per_unit,
    )
    session.add(c)
    await session.flush()
    return ModelUsageRecord(
        input_token_cost_usd=input_token_cost_usd,
        cache_read_token_cost_usd=cache_read_token_cost_usd,
        output_token_cost_usd=output_token_cost_usd,
        total_cost_usd=total_cost_usd,
        pricing_currency_code=currency_code,
        exchange_rate_usd=usd_per_unit,
    )
