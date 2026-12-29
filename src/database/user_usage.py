from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from ._audit import set_audit_admin
from ._integrity import is_unique_violation
from .schemas.message_run_usage import MessageRunUsageSchema
from .schemas.provider_models import ProviderModelSchema
from .schemas.provider_records import ProviderSchema
from .schemas.transcription_usage import TranscriptionUsageSchema
from .schemas.user_spend_limit import UserSpendLimitSchema

log = get_logger()

USER_SPEND_LIMITS_PK = "user_spend_limits_pkey"


class UserSpendLimitConflictError(Exception):
    """Raised when the User already has a spend limit."""

    def __init__(self, user_id: UUID):
        self.user_id = user_id
        super().__init__(f"Spend limit already configured for User {user_id}")


class UserSpendLimitNotFoundError(Exception):
    """Raised when the User has no spend limit."""

    def __init__(self, user_id: UUID):
        self.user_id = user_id
        super().__init__(f"No spend limit configured for User {user_id}")


@dataclass(frozen=True)
class UserSpendSummary:
    """Aggregated USD spend, token usage and transcription usage for a User over a
    half-open [from_date, to_date) period. total_spend_usd is token_spend_usd
    (message runs) plus transcription_spend_usd."""

    user_id: UUID
    from_date: datetime
    to_date: datetime
    total_spend_usd: Decimal
    token_spend_usd: Decimal
    input_token_count: int
    cache_read_token_count: int
    output_token_count: int
    total_token_count: int
    transcription_duration_seconds: Decimal
    transcription_spend_usd: Decimal


@dataclass(frozen=True)
class UserSpendLimit:
    """Spend limit configuration for a User. When has_limit is True,
    spend_limit_usd is the maximum allowed spend in USD."""

    user_id: UUID
    has_limit: bool = True
    spend_limit_usd: Decimal = Decimal("0")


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


@dataclass(frozen=True)
class TranscriptionUsageSummary:
    """Aggregated USD spend and audio duration for a single transcription Provider
    and model over a half-open [from_date, to_date) period."""

    provider_id: UUID
    provider_name: str
    model_id: str
    transcription_count: int
    total_duration_seconds: Decimal
    total_spend_usd: Decimal


def _to_spend_limit(limit: UserSpendLimitSchema) -> UserSpendLimit:
    return UserSpendLimit(
        user_id=limit.user_id,
        has_limit=limit.has_limit,
        spend_limit_usd=limit.spend_limit_usd,
    )


async def _select_spend_limit_row(
    session: AsyncSession, user_id: UUID
) -> UserSpendLimitSchema | None:
    return (
        await session.execute(
            select(UserSpendLimitSchema).where(UserSpendLimitSchema.user_id == user_id)
        )
    ).scalar_one_or_none()


async def select_user_spend_within_period(
    session: AsyncSession, from_date: datetime, to_date: datetime, user_id: UUID
) -> UserSpendSummary:
    """Sums the User's spend and usage with created_at in [from_date, to_date):
    total_cost_usd and token counts across their message runs, plus the duration
    and cost of their transcriptions. total_spend_usd includes both, so
    transcriptions count towards the spend limit. Returns zeros when nothing falls
    in the period."""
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
    token_spend_usd = row.total_spend_usd or Decimal("0")
    input_token_count = row.input_token_count or 0
    cache_read_token_count = row.cache_read_token_count or 0
    output_token_count = row.output_token_count or 0
    total_token_count = input_token_count + cache_read_token_count + output_token_count
    transcriptions = await select_total_transcription_spend(
        session=session, from_date=from_date, to_date=to_date, user_id=user_id
    )
    transcription_duration_seconds = sum(
        (t.total_duration_seconds for t in transcriptions), Decimal("0")
    )
    transcription_spend_usd = sum(
        (t.total_spend_usd for t in transcriptions), Decimal("0")
    )
    total_spend_usd = token_spend_usd + transcription_spend_usd
    log.debug(
        f"Spend for User {user_id} (from {from_date} to {to_date}): "
        f"total_spend_usd={total_spend_usd}, token_spend_usd={token_spend_usd}, "
        f"transcription_spend_usd={transcription_spend_usd}, "
        f"total_token_count={total_token_count}."
    )
    return UserSpendSummary(
        user_id=user_id,
        from_date=from_date,
        to_date=to_date,
        total_spend_usd=total_spend_usd,
        token_spend_usd=token_spend_usd,
        input_token_count=input_token_count,
        cache_read_token_count=cache_read_token_count,
        output_token_count=output_token_count,
        total_token_count=total_token_count,
        transcription_duration_seconds=transcription_duration_seconds,
        transcription_spend_usd=transcription_spend_usd,
    )


async def insert_user_spend_limit_by_user_id(
    session: AsyncSession,
    user_id: UUID,
    spend_limit_usd: Decimal,
    has_limit: bool,
    created_by: UUID | None = None,
) -> UserSpendLimit:
    """Inserts a new spend limit for the User and returns it.

    created_by is the ID of the Admin who configured the limit, None for a system
    change. It is stored in both created_by and updated_by.

    A User has at most one spend limit. The primary key enforces that, so there is no
    separate existence check. Wrap the call in a savepoint (session.begin_nested()) to
    keep using the session after a conflict.

    Raises:
        UserSpendLimitConflictError: If the User already has a spend limit.
        IntegrityError: Any other integrity violation (e.g. an unknown User),
            re-raised unchanged.
    """
    spend_limit = UserSpendLimitSchema(
        user_id=user_id,
        has_limit=has_limit,
        spend_limit_usd=spend_limit_usd,
        created_by=created_by,
        updated_by=created_by,
    )
    session.add(spend_limit)
    try:
        await session.flush()
    except IntegrityError as e:
        if is_unique_violation(e, USER_SPEND_LIMITS_PK):
            raise UserSpendLimitConflictError(user_id=user_id) from e
        raise
    log.debug(
        f"Spend limit added for User {user_id}: has_limit={has_limit}, "
        f"spend_limit_usd={spend_limit_usd}."
    )
    return _to_spend_limit(spend_limit)


async def update_user_spend_limit_by_user_id(
    session: AsyncSession,
    user_id: UUID,
    spend_limit_usd: Decimal | None = None,
    has_limit: bool | None = None,
    updated_by: UUID | None = None,
) -> UserSpendLimit:
    """Updates the User's spend limit and returns it. Fields left as None are not
    changed, and nothing is written when no fields are given.

    updated_by is the ID of the Admin making the change, None for a system change. The
    database trigger writes it to `updated_by`, along with the database role.

    Raises:
        UserSpendLimitNotFoundError: If the User has no spend limit.
    """
    changes: dict[str, Decimal | bool] = {}
    if spend_limit_usd is not None:
        changes["spend_limit_usd"] = spend_limit_usd
    if has_limit is not None:
        changes["has_limit"] = has_limit
    if changes:
        await set_audit_admin(session, updated_by)
        spend_limit = (
            await session.execute(
                update(UserSpendLimitSchema)
                .where(UserSpendLimitSchema.user_id == user_id)
                .values(**changes)
                .returning(UserSpendLimitSchema)
            )
        ).scalar_one_or_none()
    else:
        spend_limit = await _select_spend_limit_row(session, user_id)
    if spend_limit is None:
        raise UserSpendLimitNotFoundError(user_id=user_id)
    log.debug(
        f"Spend limit updated for User {user_id}: has_limit={spend_limit.has_limit}, "
        f"spend_limit_usd={spend_limit.spend_limit_usd}."
    )
    return _to_spend_limit(spend_limit)


async def select_user_spend_limit_by_user_id(
    session: AsyncSession, user_id: UUID
) -> UserSpendLimit:
    """Returns the User's spend limit. If none is configured, returns (without
    persisting) a restricted limit of $0 (has_limit=True) so the User cannot spend."""
    spend_limit = await _select_spend_limit_row(session, user_id)
    if spend_limit is None:
        log.debug(
            f"No spend limit found for User {user_id}, defaulting to restricted spend limit."
        )
        return UserSpendLimit(
            user_id=user_id, has_limit=True, spend_limit_usd=Decimal("0")
        )
    return _to_spend_limit(spend_limit)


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


async def select_total_transcription_spend(
    session: AsyncSession,
    from_date: datetime,
    to_date: datetime,
    user_id: UUID | None = None,
) -> list[TranscriptionUsageSummary]:
    """Sums transcription_cost_usd and duration_seconds across transcriptions with
    created_at in [from_date, to_date), grouped by Provider and model. When user_id
    is given, only that User's transcriptions are included; otherwise all Users.
    Returns an empty list when no transcriptions fall in the period."""
    filters = [
        TranscriptionUsageSchema.created_at >= from_date,
        TranscriptionUsageSchema.created_at < to_date,
    ]
    if user_id is not None:
        filters.append(TranscriptionUsageSchema.user_id == user_id)
    rows = (
        await session.execute(
            select(
                ProviderSchema.id.label("provider_id"),
                ProviderSchema.name.label("provider_name"),
                TranscriptionUsageSchema.model_id,
                func.count().label("transcription_count"),
                func.coalesce(
                    func.sum(TranscriptionUsageSchema.duration_seconds), Decimal("0")
                ).label("total_duration_seconds"),
                func.coalesce(
                    func.sum(TranscriptionUsageSchema.transcription_cost_usd),
                    Decimal("0"),
                ).label("total_spend_usd"),
            )
            .join(
                ProviderSchema,
                TranscriptionUsageSchema.provider_id == ProviderSchema.id,
            )
            .where(*filters)
            .group_by(
                ProviderSchema.id,
                ProviderSchema.name,
                TranscriptionUsageSchema.model_id,
            )
        )
    ).all()
    results = [
        TranscriptionUsageSummary(
            provider_id=row.provider_id,
            provider_name=row.provider_name,
            model_id=row.model_id,
            transcription_count=row.transcription_count,
            total_duration_seconds=row.total_duration_seconds or Decimal("0"),
            total_spend_usd=row.total_spend_usd or Decimal("0"),
        )
        for row in rows
    ]
    scope = f"User {user_id}" if user_id is not None else "all Users"
    log.debug(
        f"Total transcription spend for {scope} (from {from_date} to {to_date}): "
        f"{len(results)} models, "
        f"total_spend_usd={sum(r.total_spend_usd for r in results)}."
    )
    return results
