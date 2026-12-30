from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from security.encryption import encrypt

from ._audit import set_audit_admin
from ._integrity import is_unique_violation
from .currency_conversion import select_exchange_rate
from .schemas.transcription_access import TranscriptionAccessSchema
from .schemas.transcription_records import TranscriptionRecordSchema
from .schemas.transcription_usage import TranscriptionUsageSchema

log = get_logger()

SECONDS_PER_MINUTE = Decimal(60)

TRANSCRIPTION_ACCESS_PK = "transcription_access_pkey"


class TranscriptionUserAccessError(Exception):
    """Raised when a User does not have access to the transcription functions."""

    def __init__(self, user_id: UUID):
        self.user_id = user_id
        super().__init__(f"User {user_id} is missing transcription privileges")


class TranscriptionAccessConflictError(Exception):
    """Raised when an access record for the User already exists."""

    def __init__(self, user_id: UUID):
        self.user_id = user_id
        super().__init__(f"Access record for User {user_id} already exists")


class TranscriptionAccessNotFoundError(Exception):
    """Raised when no access record exists for the User."""

    def __init__(self, user_id: UUID):
        self.user_id = user_id
        super().__init__(f"Access record for User {user_id} does not exist")


@dataclass(frozen=True)
class TranscriptionRecord:
    transcription_id: UUID
    transcribed_text: str
    transcription_cost_usd: Decimal
    pricing_currency_code: str
    exchange_rate_usd: Decimal


@dataclass(frozen=True)
class TranscriptionAccessRecord:
    user_id: UUID
    has_access: bool


def _cost_usd(
    duration_seconds: Decimal, cost_per_minute: Decimal, usd_per_unit: Decimal
) -> Decimal:
    """Cost of a transcription in USD, given its duration, the per-minute price in
    the pricing currency and the USD value of one unit of that currency."""
    return (duration_seconds * cost_per_minute * usd_per_unit) / SECONDS_PER_MINUTE


async def _insert_transcription_record_by_user_id(
    session: AsyncSession, user_id: UUID, input: str
) -> UUID:
    r = TranscriptionRecordSchema(
        user_id=user_id, encrypted_transcribed_text=encrypt(input)
    )
    session.add(r)
    await session.flush()
    return r.transcription_id


async def _insert_transcription_usage(
    session: AsyncSession,
    transcription_id: UUID,
    user_id: UUID,
    provider_id: UUID,
    model_id: str,
    duration_seconds: Decimal,
    cost_per_minute: Decimal,
    transcription_cost_usd: Decimal,
    pricing_currency_code: str,
    exchange_rate_usd: Decimal,
) -> None:
    u = TranscriptionUsageSchema(
        transcription_id=transcription_id,
        user_id=user_id,
        provider_id=provider_id,
        model_id=model_id,
        duration_seconds=duration_seconds,
        cost_per_minute=cost_per_minute,
        transcription_cost_usd=transcription_cost_usd,
        pricing_currency_code=pricing_currency_code,
        exchange_rate_usd=exchange_rate_usd,
    )
    session.add(u)
    await session.flush()


async def select_user_transcription_access_by_user_id(
    session: AsyncSession, user_id: UUID
) -> UUID:
    a = (
        await session.execute(
            select(TranscriptionAccessSchema.user_id).where(
                TranscriptionAccessSchema.user_id == user_id,
                TranscriptionAccessSchema.has_access.is_(True),
            )
        )
    ).scalar_one_or_none()
    if not a:
        raise TranscriptionUserAccessError(user_id=user_id)
    return a


async def select_transcription_access_status_by_user_id(
    session: AsyncSession, user_id: UUID
) -> bool:
    """Returns whether a User currently has access to the transcription functions.

    Unlike select_user_transcription_access_by_user_id, this does not raise when
    the User has no access; it returns False instead. Returns True only when an
    access record exists with has_access set to True.

    Args:
        session: The async database session.
        user_id: The ID of the User to check.

    Returns:
        True if the User has transcription access, False otherwise.
    """
    a = (
        await session.execute(
            select(TranscriptionAccessSchema.has_access).where(
                TranscriptionAccessSchema.user_id == user_id
            )
        )
    ).scalar_one_or_none()
    return bool(a) if a is not None else False


async def insert_transcription_access_by_user_id(
    session: AsyncSession, user_id: UUID, created_by: UUID | None = None
) -> TranscriptionAccessRecord:
    """Grants a User access to the transcription functions.

    Inserts a new row into the transcription_access table with has_access set
    to True. The insert is only flushed, not committed; the caller owns the
    transaction.

    Args:
        session: The async database session.
        user_id: The ID of the User being granted access.
        created_by: The ID of the Admin performing the grant, or None for
            system-initiated changes. Stored in both created_by and updated_by.

    Returns:
        A TranscriptionAccessRecord describing the granted access.

    Raises:
        TranscriptionAccessConflictError: If an access record for this User
            already exists.
        IntegrityError: Any other integrity violation (e.g. a foreign key
            violation), re-raised unchanged.
    """
    a = TranscriptionAccessSchema(
        user_id=user_id, has_access=True, created_by=created_by, updated_by=created_by
    )
    session.add(a)
    try:
        await session.flush()
    except IntegrityError as e:
        if is_unique_violation(e, TRANSCRIPTION_ACCESS_PK):
            raise TranscriptionAccessConflictError(user_id=user_id) from e
        raise
    return TranscriptionAccessRecord(user_id=user_id, has_access=True)


async def update_transcription_access_by_user_id(
    session: AsyncSession,
    user_id: UUID,
    has_access: bool,
    updated_by: UUID | None = None,
) -> TranscriptionAccessRecord:
    """Enables or disables a User's access to the transcription functions.

    Sets has_access on the existing transcription_access row; the row is
    updated, never deleted, so the audit history is preserved. The update is
    a single UPDATE ... RETURNING statement, so an unknown user_id is detected
    atomically. ``updated_by`` is written by the database audit trigger from
    the Admin given here (via set_audit_admin), along with ``updated_at`` and
    ``updated_by_role``. The update is executed but not committed; committing
    is the caller's responsibility.

    Args:
        session: The async database session.
        user_id: The ID of the User whose access is changed.
        has_access: True to enable access, False to disable it.
        updated_by: The ID of the Admin making the change, or None for a
            system-initiated change.

    Returns:
        A TranscriptionAccessRecord reflecting the new access state.

    Raises:
        TranscriptionAccessNotFoundError: If no access record exists for this
            User.
    """
    await set_audit_admin(session, updated_by)
    a = (
        await session.execute(
            update(TranscriptionAccessSchema)
            .where(TranscriptionAccessSchema.user_id == user_id)
            .values(has_access=has_access)
            .returning(
                TranscriptionAccessSchema.user_id,
                TranscriptionAccessSchema.has_access,
            )
        )
    ).one_or_none()
    if a is None:
        raise TranscriptionAccessNotFoundError(user_id=user_id)
    log.info(f"Transcription access for User {user_id} set to has_access={has_access}.")
    return TranscriptionAccessRecord(user_id=a.user_id, has_access=a.has_access)


async def insert_transcription_record_by_user_id(
    session: AsyncSession,
    user_id: UUID,
    input: str,
    provider_id: UUID,
    model_id: str,
    duration_seconds: Decimal,
    cost_per_minute: Decimal,
    pricing_currency_code: str,
) -> TranscriptionRecord:
    """Inserts the transcription record and its usage row and returns the record.

    The exchange rate is fetched when pricing_currency_code is not USD, and the
    USD cost is derived from it. The inserts are flushed but not committed;
    committing is the caller's responsibility.

    Raises:
        ExchangeRateUnavailableError: If the currency is not USD and no rate can
            be fetched or found.
    """
    currency_code = pricing_currency_code.upper()
    usd_per_unit = (
        Decimal(1)
        if currency_code == "USD"
        else await select_exchange_rate(
            session=session, base_currency=currency_code, quote_currency="USD"
        )
    )
    transcription_cost_usd = _cost_usd(duration_seconds, cost_per_minute, usd_per_unit)
    transcription_id = await _insert_transcription_record_by_user_id(
        session=session, user_id=user_id, input=input
    )
    await _insert_transcription_usage(
        session=session,
        transcription_id=transcription_id,
        user_id=user_id,
        provider_id=provider_id,
        model_id=model_id,
        duration_seconds=duration_seconds,
        cost_per_minute=cost_per_minute,
        transcription_cost_usd=transcription_cost_usd,
        pricing_currency_code=currency_code,
        exchange_rate_usd=usd_per_unit,
    )
    return TranscriptionRecord(
        transcription_id=transcription_id,
        transcribed_text=input,
        transcription_cost_usd=transcription_cost_usd,
        pricing_currency_code=currency_code,
        exchange_rate_usd=usd_per_unit,
    )
