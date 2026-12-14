import uuid
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.inference import helpers
from api.v1.inference.helpers import resolve_thread_id, resolve_user_spend
from database.message_threads import ThreadNotFoundError
from database.user_usage import UserSpendLimit, UserSpendSummary

USER_ID = uuid.uuid4()
THREAD_ID = uuid.uuid4()
NEW_THREAD_ID = uuid.uuid4()

pytestmark = pytest.mark.asyncio


@pytest.fixture
def session():
    return MagicMock(spec=AsyncSession)


def freeze_now(monkeypatch, now: datetime) -> None:
    """Makes datetime.now() inside the helpers module return `now`."""

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(helpers, "datetime", FrozenDatetime)


class TestResolveThreadId:
    @pytest.fixture
    def insert_thread(self, monkeypatch):
        mock = AsyncMock(return_value=NEW_THREAD_ID)
        monkeypatch.setattr(helpers, "insert_message_thread", mock)
        return mock

    @pytest.fixture
    def select_thread(self, monkeypatch):
        mock = AsyncMock(return_value=THREAD_ID)
        monkeypatch.setattr(helpers, "select_message_thread_by_thread_id", mock)
        return mock

    async def test_creates_new_thread_when_thread_id_is_none(
        self, session, insert_thread, select_thread
    ):
        result = await resolve_thread_id(session=session, user_id=USER_ID)

        assert result == NEW_THREAD_ID
        insert_thread.assert_awaited_once_with(session=session, user_id=USER_ID)
        select_thread.assert_not_awaited()

    async def test_returns_existing_thread_id(
        self, session, insert_thread, select_thread
    ):
        result = await resolve_thread_id(
            session=session, user_id=USER_ID, thread_id=THREAD_ID
        )

        assert result == THREAD_ID
        select_thread.assert_awaited_once_with(
            session=session, thread_id=THREAD_ID, user_id=USER_ID
        )
        insert_thread.assert_not_awaited()

    async def test_raises_404_when_thread_not_found(
        self, session, insert_thread, select_thread
    ):
        select_thread.side_effect = ThreadNotFoundError(f"Thread {THREAD_ID} not found")

        with pytest.raises(HTTPException) as exc_info:
            await resolve_thread_id(
                session=session, user_id=USER_ID, thread_id=THREAD_ID
            )

        assert exc_info.value.status_code == status.HTTP_404_NOT_FOUND
        assert exc_info.value.detail == f"Thread {THREAD_ID} not found"
        assert isinstance(exc_info.value.__cause__, ThreadNotFoundError)
        insert_thread.assert_not_awaited()


class TestResolveUserSpend:
    @pytest.fixture
    def select_limit(self, monkeypatch):
        mock = AsyncMock()
        monkeypatch.setattr(helpers, "select_user_spend_limit_by_user_id", mock)
        return mock

    @pytest.fixture
    def select_spend(self, monkeypatch):
        async def _spend(session, from_date, to_date, user_id):
            return UserSpendSummary(
                user_id=user_id,
                from_date=from_date,
                to_date=to_date,
                total_spend_usd=select_spend.total,
                input_token_count=0,
                cache_read_token_count=0,
                output_token_count=0,
                total_token_count=0,
            )

        select_spend = AsyncMock(side_effect=_spend)
        select_spend.total = Decimal("0")
        monkeypatch.setattr(helpers, "select_user_spend_within_period", select_spend)
        return select_spend

    def set_limit(self, select_limit, spend_limit_usd: str, has_limit: bool = True):
        select_limit.return_value = UserSpendLimit(
            user_id=USER_ID,
            has_limit=has_limit,
            spend_limit_usd=Decimal(spend_limit_usd),
        )

    async def test_returns_none_when_user_has_no_limit(
        self, session, select_limit, select_spend
    ):
        self.set_limit(select_limit, "0", has_limit=False)

        assert await resolve_user_spend(session=session, user_id=USER_ID) is None
        select_limit.assert_awaited_once_with(session=session, user_id=USER_ID)
        select_spend.assert_not_awaited()

    async def test_raises_429_when_limit_is_zero(
        self, session, select_limit, select_spend
    ):
        self.set_limit(select_limit, "0")

        with pytest.raises(HTTPException) as exc_info:
            await resolve_user_spend(session=session, user_id=USER_ID)

        assert exc_info.value.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        assert "no spend allowed" in exc_info.value.detail
        select_spend.assert_not_awaited()

    async def test_returns_none_when_spend_below_limit(
        self, session, select_limit, select_spend
    ):
        self.set_limit(select_limit, "100")
        select_spend.total = Decimal("99.99")

        assert await resolve_user_spend(session=session, user_id=USER_ID) is None
        select_spend.assert_awaited_once()

    @pytest.mark.parametrize("total", ["100", "100.01", "250"])
    async def test_raises_429_when_spend_at_or_above_limit(
        self, session, select_limit, select_spend, total
    ):
        self.set_limit(select_limit, "100")
        select_spend.total = Decimal(total)

        with pytest.raises(HTTPException) as exc_info:
            await resolve_user_spend(session=session, user_id=USER_ID)

        assert exc_info.value.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        assert exc_info.value.detail == "Reached monthly spend limit: USD 100"

    @pytest.mark.parametrize(
        ("now", "expected_from", "expected_to"),
        [
            (
                datetime(2026, 6, 15, 13, 45, 12, 999, tzinfo=UTC),
                datetime(2026, 6, 1, tzinfo=UTC),
                datetime(2026, 7, 1, tzinfo=UTC),
            ),
            (
                datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC),
                datetime(2026, 12, 1, tzinfo=UTC),
                datetime(2027, 1, 1, tzinfo=UTC),
            ),
            (
                datetime(2028, 2, 29, 12, tzinfo=UTC),
                datetime(2028, 2, 1, tzinfo=UTC),
                datetime(2028, 3, 1, tzinfo=UTC),
            ),
            (
                datetime(2026, 1, 31, tzinfo=UTC),
                datetime(2026, 1, 1, tzinfo=UTC),
                datetime(2026, 2, 1, tzinfo=UTC),
            ),
        ],
        ids=["mid-month", "year-rollover", "leap-february", "end-of-january"],
    )
    async def test_queries_current_calendar_month_in_utc(
        self,
        monkeypatch,
        session,
        select_limit,
        select_spend,
        now,
        expected_from,
        expected_to,
    ):
        freeze_now(monkeypatch, now)
        self.set_limit(select_limit, "100")

        await resolve_user_spend(session=session, user_id=USER_ID)

        select_spend.assert_awaited_once_with(
            session=session,
            from_date=expected_from,
            to_date=expected_to,
            user_id=USER_ID,
        )
