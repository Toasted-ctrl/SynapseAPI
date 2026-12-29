from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from security.encryption import encrypt

from .currency_conversion import select_exchange_rate
from .schemas.transcription_access import TranscriptionAccessSchema
from .schemas.transcription_records import TranscriptionRecordSchema
from .schemas.transcription_usage import TranscriptionUsageSchema

log = get_logger()

SECONDS_PER_MINUTE = Decimal(60)


class TranscriptionUserAccessError(Exception):
    """Raised when a User does not have access to the transcription functions."""

    def __init__(self, user_id: UUID):
        self.user_id = user_id
        super().__init__(f"User {user_id} is missing transcription privileges")


@dataclass(frozen=True)
class TranscriptionRecord:
    transcription_id: UUID
    transcribed_text: str
    transcription_cost_usd: Decimal
    pricing_currency_code: str
    exchange_rate_usd: Decimal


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
