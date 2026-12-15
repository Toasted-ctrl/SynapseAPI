from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .schemas.provider_models_pricing import ProviderModelPricingSchema

log = get_logger()


class ModelPricingConflictError(ValueError):
    """Raised when pricing details already exist for the model_id."""

    pass


@dataclass(frozen=True)
class ModelPricingRecord:
    """Pricing details for a provider model, in price per 1M tokens."""

    model_id: UUID
    created_at: datetime
    updated_at: datetime
    currency_code: str
    input_m_tok: Decimal | None = None
    cache_read_m_tok: Decimal | None = None
    output_m_tok: Decimal | None = None


async def insert_model_pricing_by_model_uuid(
    model_uuid: UUID,
    session: AsyncSession,
    currency_code: str,
    created_by: UUID | None = None,
    input_m_tok: Decimal | None = None,
    cache_read_m_tok: Decimal | None = None,
    output_m_tok: Decimal | None = None,
) -> ModelPricingRecord:
    """Insert per-million-token pricing for a provider model.

    Args:
        model_id: UUID of the provider model the pricing applies to.
        session: Async database session. The insert is flushed and refreshed
            but not committed; committing is the caller's responsibility.
        currency_code: Currency of the price fields (e.g. "USD").
        created_by: Admin user ID recorded in the audit columns, if any.
        input_m_tok: Price per 1M input tokens, or None if not priced.
        cache_read_m_tok: Price per 1M cache-read tokens, or None if not priced.
        output_m_tok: Price per 1M output tokens, or None if not priced.

    Returns:
        The inserted pricing as a ModelPricingRecord.

    Raises:
        ModelPricingConflictError: If pricing already exists for model_id.
    """
    exists = (
        await session.execute(
            select(ProviderModelPricingSchema).where(
                ProviderModelPricingSchema.model_id == model_uuid
            )
        )
    ).scalar_one_or_none()
    if exists:
        raise ModelPricingConflictError(
            f"Pricing already exists for model {model_uuid}"
        )
    p = ProviderModelPricingSchema(
        model_id=model_uuid,
        input=input_m_tok,
        cache_read=cache_read_m_tok,
        output=output_m_tok,
        currency_code=currency_code,
        created_by=created_by,
        updated_by=created_by,
    )
    session.add(p)
    await session.flush()
    await session.refresh(p)
    log.info(
        f"Pricing details inserted for model {p.model_id}: in={p.input}, cache_read={p.cache_read}, out={p.output}."
    )
    return ModelPricingRecord(
        model_id=p.model_id,
        created_at=p.created_at,
        updated_at=p.updated_at,
        currency_code=p.currency_code,
        input_m_tok=p.input,
        cache_read_m_tok=p.cache_read,
        output_m_tok=p.output,
    )


class ModelPricingNotFoundError(LookupError):
    """Raised when a model's pricing cannot be found."""


async def select_model_pricing_by_model_uuid(
    session: AsyncSession, model_uuid: UUID
) -> ModelPricingRecord:
    """Fetch per-million-token pricing for a provider model.

    Args:
        session: Async database session.
        model_uuid: UUID of the provider model whose pricing to fetch.

    Returns:
        The pricing as a ModelPricingRecord.

    Raises:
        ModelPricingNotFoundError: If no pricing exists for model_uuid.
    """
    p = (
        await session.execute(
            select(ProviderModelPricingSchema).where(
                ProviderModelPricingSchema.model_id == model_uuid
            )
        )
    ).scalar_one_or_none()
    if not p:
        raise ModelPricingNotFoundError(
            f"Could not locate pricing for model {model_uuid}"
        )
    return ModelPricingRecord(
        model_id=p.model_id,
        created_at=p.created_at,
        updated_at=p.updated_at,
        currency_code=p.currency_code,
        input_m_tok=p.input,
        cache_read_m_tok=p.cache_read,
        output_m_tok=p.output,
    )


async def select_model_pricing_by_model_uuids(
    session: AsyncSession, model_uuids: list[UUID]
) -> dict[UUID, ModelPricingRecord]:
    """Fetch per-million-token pricing for multiple provider models in one query.

    Args:
        session: Async database session.
        model_uuids: UUIDs of the provider models whose pricing to fetch.

    Returns:
        A dict mapping each model UUID to its ModelPricingRecord.
        Models without pricing are simply absent from the dict.
    """
    if not model_uuids:
        return {}
    rows = (
        (
            await session.execute(
                select(ProviderModelPricingSchema).where(
                    ProviderModelPricingSchema.model_id.in_(model_uuids)
                )
            )
        )
        .scalars()
        .all()
    )
    return {
        p.model_id: ModelPricingRecord(
            model_id=p.model_id,
            created_at=p.created_at,
            updated_at=p.updated_at,
            currency_code=p.currency_code,
            input_m_tok=p.input,
            cache_read_m_tok=p.cache_read,
            output_m_tok=p.output,
        )
        for p in rows
    }


async def update_model_pricing_by_model_uuid(
    model_uuid: UUID,
    session: AsyncSession,
    currency_code: str,
    updated_by: UUID | None = None,
    input_m_tok: Decimal | None = None,
    cache_read_m_tok: Decimal | None = None,
    output_m_tok: Decimal | None = None,
) -> ModelPricingRecord:
    """Update pricing for a provider model.

    Args:
        model_uuid: UUID of the provider model the pricing applies to.
        session: Async database session. The change is flushed and refreshed
            but not committed; committing is the caller's responsibility.
        currency_code: Currency of the price fields (e.g. "USD").
        updated_by: Admin user ID recorded in the audit columns, if any.
        input_m_tok: Price per 1M input tokens, or None if not priced.
        cache_read_m_tok: Price per 1M cache-read tokens, or None if not priced.
        output_m_tok: Price per 1M output tokens, or None if not priced.

    Returns:
        The updated pricing as a ModelPricingRecord.

    Raises:
        ModelPricingNotFoundError: If no pricing exists for model_uuid.
    """
    p = (
        await session.execute(
            select(ProviderModelPricingSchema).where(
                ProviderModelPricingSchema.model_id == model_uuid
            )
        )
    ).scalar_one_or_none()
    if p is None:
        raise ModelPricingNotFoundError(
            f"Could not locate pricing for model {model_uuid}"
        )
    p.input = input_m_tok
    p.cache_read = cache_read_m_tok
    p.output = output_m_tok
    p.currency_code = currency_code
    p.updated_by = updated_by
    await session.flush()
    await session.refresh(p)
    log.info(
        f"Pricing details updated for model {p.model_id}: in={p.input}, cache_read={p.cache_read}, out={p.output}."
    )
    return ModelPricingRecord(
        model_id=p.model_id,
        created_at=p.created_at,
        updated_at=p.updated_at,
        currency_code=p.currency_code,
        input_m_tok=p.input,
        cache_read_m_tok=p.cache_read,
        output_m_tok=p.output,
    )
