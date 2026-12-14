import uuid
from datetime import datetime
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import pytest
from db_helpers import make_session, params, row

from database.message_run_usage import (
    ModelUsageRecord,
    _cost_usd,
    insert_message_run_usage,
)
from database.schemas.message_run_usage import MessageRunUsageSchema

RUN_ID = uuid.uuid4()
THREAD_ID = uuid.uuid4()
USER_ID = uuid.uuid4()
MODEL_UUID = uuid.uuid4()


def pricing_row(**overrides):
    fields = dict(
        model_id=MODEL_UUID,
        created_at=datetime.now(),
        updated_at=datetime.now(),
        currency_code="USD",
        input=Decimal("3.0"),
        cache_read=Decimal("0.3"),
        output=Decimal("15.0"),
    )
    fields.update(overrides)
    return row(**fields)


async def call_insert(session, **overrides):
    kwargs = dict(
        session=session,
        input_token_count=1_000_000,
        cache_read_token_count=500_000,
        output_token_count=200_000,
        run_id=RUN_ID,
        thread_id=THREAD_ID,
        user_id=USER_ID,
        model_uuid=MODEL_UUID,
    )
    kwargs.update(overrides)
    return await insert_message_run_usage(**kwargs)


class TestInsertMessageRunUsage:
    pytestmark = pytest.mark.asyncio

    async def test_inserts_usage_with_computed_costs(self):
        session = make_session(execute=[pricing_row()])

        result = await call_insert(session)

        assert result == ModelUsageRecord(
            input_token_cost_usd=Decimal("3.0"),
            cache_read_token_cost_usd=Decimal("0.15"),
            output_token_cost_usd=Decimal("3.0"),
            total_cost_usd=Decimal("6.15"),
            pricing_currency_code="USD",
            exchange_rate_usd=Decimal(1),
        )
        [added] = session.added
        assert isinstance(added, MessageRunUsageSchema)
        assert added.run_id == RUN_ID
        assert added.thread_id == THREAD_ID
        assert added.user_id == USER_ID
        assert added.model_uuid == MODEL_UUID
        assert added.input_token_count == 1_000_000
        assert added.cache_read_token_count == 500_000
        assert added.output_token_count == 200_000
        assert added.input_token_cost_usd == Decimal("3.0")
        assert added.cache_read_token_cost_usd == Decimal("0.15")
        assert added.output_token_cost_usd == Decimal("3.0")
        assert added.total_cost_usd == Decimal("6.15")
        assert added.pricing_currency_code == "USD"
        assert added.exchange_rate_usd == Decimal(1)
        session.flush.assert_awaited_once()

    async def test_usd_pricing_does_not_look_up_exchange_rate(self):
        session = make_session(execute=[pricing_row(currency_code="USD")])

        with patch(
            "database.message_run_usage.select_exchange_rate", AsyncMock()
        ) as select_rate:
            await call_insert(session)

        select_rate.assert_not_awaited()

    async def test_converts_non_usd_pricing_to_usd(self):
        session = make_session(execute=[pricing_row(currency_code="EUR")])

        with patch(
            "database.message_run_usage.select_exchange_rate",
            AsyncMock(return_value=Decimal("1.1")),
        ) as select_rate:
            result = await call_insert(session)

        select_rate.assert_awaited_once_with(
            session=session, base_currency="EUR", quote_currency="USD"
        )
        # Same token counts as the USD test (3.0 + 0.15 + 3.0 EUR), times 1.1.
        assert result == ModelUsageRecord(
            input_token_cost_usd=Decimal("3.3"),
            cache_read_token_cost_usd=Decimal("0.165"),
            output_token_cost_usd=Decimal("3.3"),
            total_cost_usd=Decimal("6.765"),
            pricing_currency_code="EUR",
            exchange_rate_usd=Decimal("1.1"),
        )
        [added] = session.added
        assert added.total_cost_usd == Decimal("6.765")
        assert added.pricing_currency_code == "EUR"
        assert added.exchange_rate_usd == Decimal("1.1")

    async def test_currency_code_is_case_insensitive(self):
        session = make_session(execute=[pricing_row(currency_code="usd")])

        with patch(
            "database.message_run_usage.select_exchange_rate", AsyncMock()
        ) as select_rate:
            await call_insert(session)

        select_rate.assert_not_awaited()
        [added] = session.added
        assert added.pricing_currency_code == "USD"

    async def test_zero_costs_when_pricing_fields_are_none(self):
        session = make_session(
            execute=[pricing_row(input=None, cache_read=None, output=None)]
        )

        await call_insert(session)

        [added] = session.added
        assert added.input_token_cost_usd == Decimal(0)
        assert added.cache_read_token_cost_usd == Decimal(0)
        assert added.output_token_cost_usd == Decimal(0)
        assert added.total_cost_usd == Decimal(0)

    async def test_zero_cost_when_rate_is_zero(self):
        session = make_session(
            execute=[
                pricing_row(input=Decimal(0), cache_read=Decimal(0), output=Decimal(0))
            ]
        )

        await call_insert(session)

        [added] = session.added
        assert added.total_cost_usd == Decimal(0)

    async def test_looks_up_pricing_by_model_uuid(self):
        session = make_session(execute=[pricing_row()])

        await call_insert(session)

        assert MODEL_UUID in params(session.execute.call_args)


class TestCostUsd:
    def test_none_rate_is_zero(self):
        assert _cost_usd(1_000, None, Decimal(1)) == Decimal(0)

    def test_zero_rate_is_zero(self):
        assert _cost_usd(1_000, Decimal(0), Decimal(1)) == Decimal(0)

    def test_full_million_tokens(self):
        assert _cost_usd(1_000_000, Decimal("2.5"), Decimal(1)) == Decimal("2.5")

    def test_fraction_of_a_million_tokens(self):
        assert _cost_usd(1, Decimal(1), Decimal(1)) == Decimal("0.000001")

    def test_returns_decimal(self):
        assert isinstance(_cost_usd(10, Decimal(3), Decimal(1)), Decimal)

    def test_applies_exchange_rate(self):
        assert _cost_usd(2_000_000, Decimal(3), Decimal("1.0815")) == Decimal("6.489")

    def test_none_rate_is_zero_regardless_of_exchange_rate(self):
        assert _cost_usd(1_000, None, Decimal("1.0815")) == Decimal(0)
