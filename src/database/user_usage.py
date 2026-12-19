from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .schemas.message_run_usage import MessageRunUsageSchema
from .schemas.provider_models import ProviderModelSchema
from .schemas.provider_records import ProviderSchema
from .schemas.user_spend_limit import UserSpendLimitSchema

log = get_logger()


@dataclass(frozen=True)
class UserSpendSummary:
    """Aggregated USD spend and token usage for a User over a half-open
    [from_date, to_date) period."""

    user_id: UUID
    from_date: datetime
    to_date: datetime
    total_spend_usd: Decimal
    input_token_count: int
    cache_read_token_count: int
    output_token_count: int
    total_token_count: int


async def select_user_spend_within_period(
    session: AsyncSession, from_date: datetime, to_date: datetime, user_id: UUID
) -> UserSpendSummary:
    """Sums total_cost_usd and token counts across the User's message runs with
    created_at in [from_date, to_date). Returns zeros when no runs fall in the period."""
    row = (
        await session.execute(
            select(
                func.coalesce(
                    func.sum(MessageRunUsageSchema.total_cost_usd), Decimal("0")
                ).label("total_spend_usd"),
                func.coalesce(
                    func.sum(MessageRunUsageSchema.input_token_count), 0
                ).label("input_token_count"),
                func.coalesce(
                    func.sum(MessageRunUsageSchema.cache_read_token_count), 0
                ).label("cache_read_token_count"),
                func.coalesce(
                    func.sum(MessageRunUsageSchema.output_token_count), 0
                ).label("output_token_count"),
            ).where(
                MessageRunUsageSchema.created_at >= from_date,
                MessageRunUsageSchema.created_at < to_date,
                MessageRunUsageSchema.user_id == user_id,
            )
        )
    ).one()
    total_spend_usd = row.total_spend_usd or Decimal("0")
    input_token_count = row.input_token_count or 0
    cache_read_token_count = row.cache_read_token_count or 0
    output_token_count = row.output_token_count or 0
    total_token_count = input_token_count + cache_read_token_count + output_token_count
    log.debug(
        f"Spend for User {user_id} (from {from_date} to {to_date}): "
        f"total_spend_usd={total_spend_usd}, total_token_count={total_token_count}."
    )
    return UserSpendSummary(
        user_id=user_id,
        from_date=from_date,
        to_date=to_date,
        total_spend_usd=total_spend_usd,
        input_token_count=input_token_count,
        cache_read_token_count=cache_read_token_count,
        output_token_count=output_token_count,
        total_token_count=total_token_count,
    )


@dataclass(frozen=True)
class UserSpendLimit:
    """Spend limit configuration for a User. When has_limit is True,
    spend_limit_usd is the maximum allowed spend in USD."""

    user_id: UUID
    has_limit: bool = True
    spend_limit_usd: Decimal = Decimal("0")


class UserSpendLimitConflictError(ValueError):
    """Raised when a spend limit already exists for the User ID."""


class UserSpendLimitNotFoundError(LookupError):
    """Raised when no spend limit is configured for the User ID."""


async def insert_user_spend_limit_by_user_id(
    session: AsyncSession,
    user_id: UUID,
    spend_limit_usd: Decimal,
    has_limit: bool,
    created_by: UUID | None = None,
) -> UserSpendLimit:
    """Inserts a new spend limit row for the User and returns it. Raises
    UserSpendLimitConflictError if a limit is already configured for user_id.
    created_by records the Admin who configured the limit."""
    exists = (
        await session.execute(
            select(UserSpendLimitSchema).where(UserSpendLimitSchema.user_id == user_id)
        )
    ).scalar_one_or_none()
    if exists:
        raise UserSpendLimitConflictError(
            f"Spend limit already configured for User {user_id}"
        )
    spend_limit = UserSpendLimitSchema(
        user_id=user_id,
        has_limit=has_limit,
        spend_limit_usd=spend_limit_usd,
        created_by=created_by,
        updated_by=created_by,
    )
    session.add(spend_limit)
    await session.flush()
    await session.refresh(spend_limit)
    log.debug(
        f"Spend limit added for User {spend_limit.user_id}: has_limit={spend_limit.has_limit}, spend_limit_usd={spend_limit.spend_limit_usd}."
    )
    return UserSpendLimit(
        user_id=spend_limit.user_id,
        has_limit=spend_limit.has_limit,
        spend_limit_usd=spend_limit.spend_limit_usd,
    )


async def update_user_spend_limit_by_user_id(
    session: AsyncSession,
    user_id: UUID,
    spend_limit_usd: Decimal | None = None,
    has_limit: bool | None = None,
    updated_by: UUID | None = None,
) -> UserSpendLimit:
    """Updates an existing spend limit row for the User and returns it. Fields
    left as None are unchanged. Raises UserSpendLimitNotFoundError if no limit
    is configured for user_id."""
    spend_limit = (
        await session.execute(
            select(UserSpendLimitSchema).where(UserSpendLimitSchema.user_id == user_id)
        )
    ).scalar_one_or_none()
    if not spend_limit:
        raise UserSpendLimitNotFoundError(
            f"No spend limit configured for User {user_id}"
        )
    if spend_limit_usd is not None:
        spend_limit.spend_limit_usd = spend_limit_usd
    if has_limit is not None:
        spend_limit.has_limit = has_limit
    if updated_by is not None:
        spend_limit.updated_by = updated_by
    await session.flush()
    await session.refresh(spend_limit)
    log.debug(
        f"Spend limit updated for User {spend_limit.user_id}: has_limit={spend_limit.has_limit}, spend_limit_usd={spend_limit.spend_limit_usd}."
    )
    return UserSpendLimit(
        user_id=spend_limit.user_id,
        has_limit=spend_limit.has_limit,
        spend_limit_usd=spend_limit.spend_limit_usd,
    )


async def select_user_spend_limit_by_user_id(
    session: AsyncSession, user_id: UUID
) -> UserSpendLimit:
    """Returns the User's spend limit. If none is configured, returns (without
    persisting) a restricted limit of $0 (has_limit=True) so the User cannot spend."""
    spend_limit = (
        await session.execute(
            select(UserSpendLimitSchema).where(UserSpendLimitSchema.user_id == user_id)
        )
    ).scalar_one_or_none()
    if not spend_limit:
        log.debug(
            f"No spend limit found for User {user_id}, defaulting to restricted spend limit."
        )
        return UserSpendLimit(
            user_id=user_id, has_limit=True, spend_limit_usd=Decimal("0")
        )
    return UserSpendLimit(
        user_id=spend_limit.user_id,
        has_limit=spend_limit.has_limit,
        spend_limit_usd=spend_limit.spend_limit_usd,
    )


@dataclass(frozen=True)
class ModelUsageSummary:
    """Aggregated USD spend and token usage for a single ProviderModel over a
    half-open [from_date, to_date) period."""

    model_uuid: UUID
    model_name: str
    provider_name: str
    total_spend_usd: Decimal
    input_token_count: int
    cache_read_token_count: int
    output_token_count: int
    total_token_count: int


async def select_total_spend(
    session: AsyncSession,
    from_date: datetime,
    to_date: datetime,
    user_id: UUID | None = None,
) -> list[ModelUsageSummary]:
    """Sums total_cost_usd and token counts across message runs with created_at
    in [from_date, to_date), grouped by ProviderModel. When user_id is given, only
    that User's runs are included; otherwise all Users. Returns an empty list when
    no runs fall in the period."""
    filters = [
        MessageRunUsageSchema.created_at >= from_date,
        MessageRunUsageSchema.created_at < to_date,
    ]
    if user_id is not None:
        filters.append(MessageRunUsageSchema.user_id == user_id)
    rows = (
        await session.execute(
            select(
                ProviderModelSchema.id.label("model_uuid"),
                ProviderModelSchema.name.label("model_name"),
                ProviderSchema.name.label("provider_name"),
                func.coalesce(
                    func.sum(MessageRunUsageSchema.total_cost_usd), Decimal("0")
                ).label("total_spend_usd"),
                func.coalesce(
                    func.sum(MessageRunUsageSchema.input_token_count), 0
                ).label("input_token_count"),
                func.coalesce(
                    func.sum(MessageRunUsageSchema.cache_read_token_count), 0
                ).label("cache_read_token_count"),
                func.coalesce(
                    func.sum(MessageRunUsageSchema.output_token_count), 0
                ).label("output_token_count"),
            )
            .join(
                ProviderModelSchema,
                MessageRunUsageSchema.model_uuid == ProviderModelSchema.id,
            )
            .join(ProviderSchema, ProviderModelSchema.provider_id == ProviderSchema.id)
            .where(*filters)
            .group_by(
                ProviderModelSchema.id,
                ProviderModelSchema.name,
                ProviderSchema.name,
            )
        )
    ).all()
    results = []
    for row in rows:
        total_spend_usd = row.total_spend_usd or Decimal("0")
        input_token_count = row.input_token_count or 0
        cache_read_token_count = row.cache_read_token_count or 0
        output_token_count = row.output_token_count or 0
        total_token_count = (
            input_token_count + cache_read_token_count + output_token_count
        )
        results.append(
            ModelUsageSummary(
                model_uuid=row.model_uuid,
                model_name=row.model_name,
                provider_name=row.provider_name,
                total_spend_usd=total_spend_usd,
                input_token_count=input_token_count,
                cache_read_token_count=cache_read_token_count,
                output_token_count=output_token_count,
                total_token_count=total_token_count,
            )
        )
    scope = f"User {user_id}" if user_id is not None else "all Users"
    log.debug(
        f"Total spend for {scope} (from {from_date} to {to_date}): "
        f"{len(results)} models, "
        f"total_spend_usd={sum(r.total_spend_usd for r in results)}."
    )
    return results
