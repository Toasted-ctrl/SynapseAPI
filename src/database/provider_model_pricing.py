from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from ._audit import set_audit_admin
from ._integrity import is_unique_violation
from .schemas.provider_models_pricing import ProviderModelPricingSchema

log = get_logger()

PROVIDER_MODEL_PRICING_PK = "provider_models_pricing_pkey"


class ModelPricingConflictError(Exception):
    """Raised when pricing details already exist for the model_id."""

    def __init__(self, model_uuid: UUID):
        self.model_uuid = model_uuid
        super().__init__(f"Pricing already exists for Model UUID {self.model_uuid}")


class ModelPricingNotFoundError(Exception):
    """Raised when a model's pricing cannot be found."""

    def __init__(self, model_uuid: UUID):
        self.model_uuid = model_uuid
        super().__init__(f"Pricing could not be found for Model UUID {self.model_uuid}")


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

    Uniqueness of model_uuid is enforced by the database primary key,
    so there is no separate existence check. Wrap the call in a savepoint
    (session.begin_nested()) to keep using the session after a conflict.

    Args:
        model_uuid: UUID of the provider model the pricing applies to.
        session: Async database session. The insert is flushed but not
            committed; committing is the caller's responsibility.
        currency_code: Currency of the price fields (e.g. "USD").
        created_by: Admin user ID recorded in the audit columns, if any.
        input_m_tok: Price per 1M input tokens, or None if not priced.
        cache_read_m_tok: Price per 1M cache-read tokens, or None if not priced.
        output_m_tok: Price per 1M output tokens, or None if not priced.

    Returns:
        The inserted pricing as a ModelPricingRecord. ``created_at`` and
        ``updated_at`` are server-generated and populated by the INSERT's
        RETURNING clause on flush.

    Raises:
        ModelPricingConflictError: If pricing already exists for model_uuid.
        IntegrityError: Any other integrity violation (e.g. an unknown
            ``model_uuid``), re-raised unchanged.
    """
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
    try:
        await session.flush()
    except IntegrityError as e:
        if is_unique_violation(e, PROVIDER_MODEL_PRICING_PK):
            raise ModelPricingConflictError(model_uuid=model_uuid) from e
        raise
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
        raise ModelPricingNotFoundError(model_uuid=model_uuid)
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

    All price fields are overwritten; pass None to clear a price. The update
    is a single UPDATE ... RETURNING statement, so an unknown model_uuid is
    detected atomically. ``updated_by`` is written by the database audit
    trigger from the Admin given here (via set_audit_admin), along with
    ``updated_at`` and ``updated_by_role``; RETURNING fetches all three.

    Args:
        model_uuid: UUID of the provider model the pricing applies to.
        session: Async database session. The update is executed but not
            committed; committing is the caller's responsibility.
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
    await set_audit_admin(session, updated_by)
    p = (
        (
            await session.execute(
                update(ProviderModelPricingSchema)
                .where(ProviderModelPricingSchema.model_id == model_uuid)
                .values(
                    input=input_m_tok,
                    cache_read=cache_read_m_tok,
                    output=output_m_tok,
                    currency_code=currency_code,
                )
                .returning(ProviderModelPricingSchema)
            )
        )
        .scalars()
        .one_or_none()
    )
    if p is None:
        raise ModelPricingNotFoundError(model_uuid=model_uuid)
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
