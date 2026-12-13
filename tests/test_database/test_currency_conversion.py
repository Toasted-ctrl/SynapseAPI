from datetime import UTC, date, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from db_helpers import make_session, params, row

from database.currency_conversion import (
    ExchangeRateUnavailableError,
    _fetch_rate,
    select_exchange_rate,
)

pytestmark = pytest.mark.asyncio

SOURCE_DATE = date(2026, 12, 11)


def today() -> date:
    return datetime.now(UTC).date()


class Frankfurter:
    """Stands in for the Frankfurter API; records every request it receives."""

    def __init__(self, response: httpx.Response | Exception):
        self.response = response
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


@pytest.fixture
def frankfurter():
    """Routes the module's httpx client to a fake Frankfurter. Call with the
    response (or exception) the API should give."""
    real_client = httpx.AsyncClient
    patches = []

    def install(response: httpx.Response | Exception) -> Frankfurter:
        api = Frankfurter(response)
        transport = httpx.MockTransport(api.handler)
        p = patch(
            "database.currency_conversion.httpx.AsyncClient",
            side_effect=lambda **kwargs: real_client(transport=transport, **kwargs),
        )
        p.start()
        patches.append(p)
        return api

    yield install
    for p in patches:
        p.stop()


def ok_response(rate=1.0815, source_date="2026-12-11") -> httpx.Response:
    return httpx.Response(
        200, json={"date": source_date, "base": "EUR", "quote": "USD", "rate": rate}
    )


class TestSelectExchangeRate:
    async def test_returns_stored_rate_for_today_without_fetching(self, frankfurter):
        api = frankfurter(ok_response())
        session = make_session(execute=[Decimal("1.0700")])

        rate = await select_exchange_rate(session, "EUR", "USD")

        assert rate == Decimal("1.0700")
        assert api.requests == []
        assert session.execute.await_count == 1
        assert params(session.execute.call_args) == [today(), "EUR", "USD"]

    async def test_fetches_and_stores_rate_when_none_stored_today(self, frankfurter):
        api = frankfurter(ok_response(rate=1.0815))
        session = make_session(execute=[None, None, Decimal("1.0815")])

        rate = await select_exchange_rate(session, "EUR", "USD")

        assert rate == Decimal("1.0815")
        [request] = api.requests
        assert str(request.url) == "https://api.frankfurter.dev/v2/rate/eur/usd"
        insert_call = session.execute.call_args_list[1]
        assert params(insert_call) == [
            today(),
            "EUR",
            "USD",
            Decimal("1.0815"),
            SOURCE_DATE,
        ]

    async def test_insert_ignores_conflict_with_existing_row(self, frankfurter):
        frankfurter(ok_response())
        session = make_session(execute=[None, None, Decimal("1.0815")])

        await select_exchange_rate(session, "EUR", "USD")

        insert_stmt = session.execute.call_args_list[1].args[0]
        assert "ON CONFLICT" in str(insert_stmt.compile()).upper()
        assert "DO NOTHING" in str(insert_stmt.compile()).upper()

    async def test_returns_row_stored_first_when_another_request_won_race(
        self, frankfurter
    ):
        # This request fetched 1.0815, but another request stored 1.0800 first,
        # so the insert was skipped. Every request today must use the same rate.
        frankfurter(ok_response(rate=1.0815))
        session = make_session(execute=[None, None, Decimal("1.0800")])

        rate = await select_exchange_rate(session, "EUR", "USD")

        assert rate == Decimal("1.0800")

    async def test_currency_codes_are_case_insensitive(self, frankfurter):
        api = frankfurter(ok_response())
        session = make_session(execute=[None, None, Decimal("1.0815")])

        await select_exchange_rate(session, "eur", "usd")

        assert params(session.execute.call_args_list[0]) == [today(), "EUR", "USD"]
        assert str(api.requests[0].url).endswith("/v2/rate/eur/usd")

    @pytest.mark.parametrize(
        "response",
        [
            pytest.param(httpx.Response(500, json={}), id="server-error"),
            pytest.param(httpx.ConnectError("unreachable"), id="connection-error"),
            pytest.param(httpx.ReadTimeout("timed out"), id="timeout"),
            pytest.param(
                httpx.Response(200, json={"date": "2026-12-11"}), id="no-rate"
            ),
            pytest.param(httpx.Response(200, json={"rate": 1.08}), id="no-date"),
            pytest.param(
                httpx.Response(200, json={"date": "2026-12-11", "rate": "abc"}),
                id="bad-rate",
            ),
            pytest.param(
                httpx.Response(200, json={"date": "yesterday", "rate": 1.08}),
                id="bad-date",
            ),
            pytest.param(httpx.Response(200, text="not json"), id="not-json"),
            pytest.param(httpx.Response(200, json=[]), id="not-an-object"),
        ],
    )
    async def test_falls_back_to_latest_stored_rate_when_fetch_fails(
        self, frankfurter, response
    ):
        frankfurter(response)
        fallback = row(rate=Decimal("1.0700"), rate_date=date(2026, 12, 12))
        session = make_session(execute=[None, fallback])

        rate = await select_exchange_rate(session, "EUR", "USD")

        assert rate == Decimal("1.0700")
        # Today's row lookup and the fallback lookup only: nothing is inserted,
        # so the next request tries to fetch again.
        assert session.execute.await_count == 2
        assert params(session.execute.call_args) == ["EUR", "USD", 1]

    async def test_logs_warning_when_falling_back(self, frankfurter):
        frankfurter(httpx.Response(503))
        fallback = row(rate=Decimal("1.0700"), rate_date=date(2026, 12, 12))
        session = make_session(execute=[None, fallback])

        with patch("database.currency_conversion.log") as log:
            await select_exchange_rate(session, "EUR", "USD")

        log.warning.assert_called_once()
        assert "2026-12-12" in log.warning.call_args.args[0]

    async def test_raises_when_fetch_fails_and_no_rate_stored(self, frankfurter):
        frankfurter(httpx.Response(500))
        session = make_session(execute=[None, None])

        with pytest.raises(ExchangeRateUnavailableError, match="EUR/USD") as exc:
            await select_exchange_rate(session, "EUR", "USD")

        assert isinstance(exc.value.__cause__, httpx.HTTPStatusError)
        assert session.execute.await_count == 2


class TestFetchRate:
    async def test_parses_rate_exactly_as_decimal(self, frankfurter):
        frankfurter(ok_response(rate=1.0815))

        rate, source_date = await _fetch_rate("EUR", "USD")

        # Decimal(str(...)) keeps the published digits; Decimal(1.0815) would not.
        assert rate == Decimal("1.0815")
        assert source_date == SOURCE_DATE

    async def test_raises_on_http_error_status(self, frankfurter):
        frankfurter(httpx.Response(404))

        with pytest.raises(httpx.HTTPStatusError):
            await _fetch_rate("EUR", "XXX")
