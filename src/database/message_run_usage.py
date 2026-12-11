from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .pricing import ModelPricingRecord, select_model_pricing_by_model_uuid
from .schemas.message_run_usage import MessageRunUsageSchema

log = get_logger()


PPM = Decimal(1_000_000)


def _cost_usd(token_count: int, rate_per_million: float | None) -> Decimal:
    if not rate_per_million:
        return Decimal(0)
    return (Decimal(token_count) * Decimal(str(rate_per_million))) / PPM


@dataclass(frozen=True)
class ModelUsageRecord:
    input_token_cost_usd: Decimal
    cache_read_token_cost_usd: Decimal
    output_token_cost_usd: Decimal
    total_cost_usd: Decimal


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
    # TODO: Currently no conversion done for EUR > USD, fix later.
    pricing: ModelPricingRecord = await select_model_pricing_by_model_uuid(
        session=session, model_uuid=model_uuid
    )
    input_token_cost_usd = _cost_usd(input_token_count, pricing.input_m_tok)
    cache_read_token_cost_usd = _cost_usd(
        cache_read_token_count, pricing.cache_read_m_tok
    )
    output_token_cost_usd = _cost_usd(output_token_count, pricing.output_m_tok)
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
    )
    session.add(c)
    await session.flush()
    return ModelUsageRecord(
        input_token_cost_usd=input_token_cost_usd,
        cache_read_token_cost_usd=cache_read_token_cost_usd,
        output_token_cost_usd=output_token_cost_usd,
        total_cost_usd=total_cost_usd,
    )
