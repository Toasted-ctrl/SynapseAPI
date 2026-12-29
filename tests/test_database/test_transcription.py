import uuid
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import pytest
from db_helpers import make_session, params

from database.currency_conversion import ExchangeRateUnavailableError
from database.schemas.transcription_records import TranscriptionRecordSchema
from database.schemas.transcription_usage import TranscriptionUsageSchema
from database.transcription import (
    TranscriptionRecord,
    TranscriptionUserAccessError,
    _cost_usd,
    insert_transcription_record_by_user_id,
    select_user_transcription_access_by_user_id,
)

USER_ID = uuid.uuid4()
PROVIDER_ID = uuid.uuid4()
MODEL_ID = "whisper-1"
INPUT_TEXT = "hello world"
DURATION_SECONDS = Decimal("90")
COST_PER_MINUTE = Decimal("0.2")


def make_transcription_session(**kwargs):
    """make_session plus a flush that also assigns transcription_id, which the
    database generates via gen_random_uuid() on insert."""
    session = make_session(**kwargs)
    base_flush = session.flush.side_effect

    async def _flush():
        await base_flush()
        for obj in session.added:
            if getattr(obj, "transcription_id", None) is None:
                obj.transcription_id = uuid.uuid4()

    session.flush = AsyncMock(side_effect=_flush)
    return session


async def call_insert(session, **overrides):
    kwargs = dict(
        session=session,
        user_id=USER_ID,
        input=INPUT_TEXT,
        provider_id=PROVIDER_ID,
        model_id=MODEL_ID,
        duration_seconds=DURATION_SECONDS,
        cost_per_minute=COST_PER_MINUTE,
        pricing_currency_code="USD",
    )
    kwargs.update(overrides)
    return await insert_transcription_record_by_user_id(**kwargs)


@pytest.mark.usefixtures("fake_crypto")
class TestInsertTranscriptionRecordByUserId:
    pytestmark = pytest.mark.asyncio

    async def test_inserts_record_and_usage_with_usd_pricing(self):
        session = make_transcription_session()

        result = await call_insert(session)

        [record, usage] = session.added
        assert isinstance(record, TranscriptionRecordSchema)
        assert isinstance(usage, TranscriptionUsageSchema)
        assert result == TranscriptionRecord(
            transcription_id=record.transcription_id,
            transcribed_text=INPUT_TEXT,
            transcription_cost_usd=Decimal("0.3"),
            pricing_currency_code="USD",
            exchange_rate_usd=Decimal(1),
        )
        assert record.user_id == USER_ID
        assert record.encrypted_transcribed_text == f"enc:{INPUT_TEXT}"
        assert usage.transcription_id == record.transcription_id
        assert usage.user_id == USER_ID
        assert usage.provider_id == PROVIDER_ID
        assert usage.model_id == MODEL_ID
        assert usage.duration_seconds == DURATION_SECONDS
        assert usage.cost_per_minute == COST_PER_MINUTE
        assert usage.transcription_cost_usd == Decimal("0.3")
        assert usage.pricing_currency_code == "USD"
        assert usage.exchange_rate_usd == Decimal(1)
        assert session.flush.await_count == 2

    async def test_usd_pricing_does_not_look_up_exchange_rate(self):
        session = make_transcription_session()

        with patch(
            "database.transcription.select_exchange_rate", AsyncMock()
        ) as select_rate:
            await call_insert(session)

        select_rate.assert_not_awaited()

    async def test_converts_non_usd_pricing_to_usd(self):
        session = make_transcription_session()

        with patch(
            "database.transcription.select_exchange_rate",
            AsyncMock(return_value=Decimal("1.1")),
        ) as select_rate:
            result = await call_insert(session, pricing_currency_code="EUR")

        select_rate.assert_awaited_once_with(
            session=session, base_currency="EUR", quote_currency="USD"
        )
        # Same duration and per-minute price as the USD test (90s * 0.2 = 18.0
        # EUR), times 1.1.
        assert result == TranscriptionRecord(
            transcription_id=result.transcription_id,
            transcribed_text=INPUT_TEXT,
            transcription_cost_usd=Decimal("0.33"),
            pricing_currency_code="EUR",
            exchange_rate_usd=Decimal("1.1"),
        )
        [_, usage] = session.added
        assert usage.transcription_cost_usd == Decimal("0.33")
        assert usage.pricing_currency_code == "EUR"
        assert usage.exchange_rate_usd == Decimal("1.1")

    async def test_currency_code_is_case_insensitive(self):
        session = make_transcription_session()

        with patch(
            "database.transcription.select_exchange_rate", AsyncMock()
        ) as select_rate:
            result = await call_insert(session, pricing_currency_code="usd")

        select_rate.assert_not_awaited()
        assert result.pricing_currency_code == "USD"
        [_, usage] = session.added
        assert usage.pricing_currency_code == "USD"

    async def test_lowercase_non_usd_code_is_uppercased_for_rate_lookup(self):
        session = make_transcription_session()

        with patch(
            "database.transcription.select_exchange_rate",
            AsyncMock(return_value=Decimal("1.1")),
        ) as select_rate:
            await call_insert(session, pricing_currency_code="eur")

        select_rate.assert_awaited_once_with(
            session=session, base_currency="EUR", quote_currency="USD"
        )

    async def test_returns_raw_text_but_stores_it_encrypted(self):
        session = make_transcription_session()

        result = await call_insert(session)

        [record, _] = session.added
        assert result.transcribed_text == INPUT_TEXT
        assert record.encrypted_transcribed_text == f"enc:{INPUT_TEXT}"
        assert record.encrypted_transcribed_text != INPUT_TEXT

    async def test_inserts_nothing_when_exchange_rate_is_unavailable(self):
        session = make_transcription_session()

        with patch(
            "database.transcription.select_exchange_rate",
            AsyncMock(side_effect=ExchangeRateUnavailableError("no rate")),
        ):
            with pytest.raises(ExchangeRateUnavailableError):
                await call_insert(session, pricing_currency_code="EUR")

        assert session.added == []


class TestSelectUserTranscriptionAccessByUserId:
    pytestmark = pytest.mark.asyncio

    async def test_returns_user_id_when_access_is_granted(self):
        session = make_session(execute=[USER_ID])

        result = await select_user_transcription_access_by_user_id(
            session=session, user_id=USER_ID
        )

        assert result == USER_ID
        assert USER_ID in params(session.execute.call_args)

    async def test_raises_when_user_has_no_access(self):
        session = make_session(execute=[None])

        with pytest.raises(TranscriptionUserAccessError) as exc_info:
            await select_user_transcription_access_by_user_id(
                session=session, user_id=USER_ID
            )

        assert exc_info.value.user_id == USER_ID


class TestCostUsd:
    def test_full_minute(self):
        assert _cost_usd(Decimal(60), Decimal("0.5"), Decimal(1)) == Decimal("0.5")

    def test_fraction_of_a_minute(self):
        assert _cost_usd(Decimal(30), Decimal("0.5"), Decimal(1)) == Decimal("0.25")

    def test_applies_exchange_rate(self):
        assert _cost_usd(Decimal(60), Decimal("0.5"), Decimal("1.1")) == Decimal("0.55")

    def test_zero_duration_is_zero(self):
        assert _cost_usd(Decimal(0), Decimal("0.5"), Decimal(1)) == Decimal(0)

    def test_returns_decimal(self):
        assert isinstance(_cost_usd(Decimal(10), Decimal(3), Decimal(1)), Decimal)
