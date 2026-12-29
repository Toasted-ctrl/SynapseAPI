import uuid
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.admin.user_spend import v1_read_aggregate_spend_summary as aggregate
from api.v1.admin.user_spend import v1_read_user_spend_summary as per_user
from api.v1.admin.user_spend.models import SpendLimitRead
from api.v1.helpers import SpendPeriod, resolve_period
from database.user import UserNotFoundError
from database.user_usage import (
    ModelUsageSummary,
    TranscriptionUsageSummary,
    UserSpendLimit,
)

USER_ID = uuid.uuid4()


def usage(name: str, spend: str, tokens: int) -> ModelUsageSummary:
    return ModelUsageSummary(
        model_uuid=uuid.uuid4(),
        model_name=name,
        provider_name="provider",
        total_spend_usd=Decimal(spend),
        input_token_count=tokens,
        cache_read_token_count=0,
        output_token_count=0,
        total_token_count=tokens,
    )


def transcription(model: str, spend: str, seconds: str) -> TranscriptionUsageSummary:
    return TranscriptionUsageSummary(
        provider_id=uuid.uuid4(),
        provider_name="OpenAI",
        model_id=model,
        transcription_count=1,
        total_duration_seconds=Decimal(seconds),
        total_spend_usd=Decimal(spend),
    )


@pytest.fixture
def session():
    return MagicMock(spec=AsyncSession)


@pytest.mark.asyncio
class TestAdminGetAggregateSpendSummary:
    @pytest.fixture
    def select_transcriptions(self, monkeypatch):
        mock = AsyncMock(return_value=[])
        monkeypatch.setattr(aggregate, "select_total_transcription_spend", mock)
        return mock

    async def test_sums_and_orders_models_by_spend(
        self, session, monkeypatch, select_transcriptions
    ):
        cheap, pricey = usage("cheap", "1.25", 10), usage("pricey", "4.00", 30)
        select = AsyncMock(return_value=[cheap, pricey])
        monkeypatch.setattr(aggregate, "select_total_spend", select)

        result = await aggregate.admin_get_aggregate_spend_summary(
            period=SpendPeriod.LAST_MONTH, session=session
        )

        from_date, to_date = resolve_period(SpendPeriod.LAST_MONTH)
        select.assert_awaited_once_with(
            session=session, from_date=from_date, to_date=to_date
        )
        assert result.period == SpendPeriod.LAST_MONTH
        assert result.total_spend_usd == Decimal("5.25")
        assert result.token_spend_usd == Decimal("5.25")
        assert result.total_token_count == 40
        assert [m.model_name for m in result.models] == ["pricey", "cheap"]

    async def test_adds_transcriptions_to_total(
        self, session, monkeypatch, select_transcriptions
    ):
        monkeypatch.setattr(
            aggregate,
            "select_total_spend",
            AsyncMock(return_value=[usage("chat", "2.00", 10)]),
        )
        select_transcriptions.return_value = [
            transcription("small", "0.01", "60"),
            transcription("large", "0.50", "600"),
        ]

        result = await aggregate.admin_get_aggregate_spend_summary(
            period=SpendPeriod.LAST_MONTH, session=session
        )

        from_date, to_date = resolve_period(SpendPeriod.LAST_MONTH)
        select_transcriptions.assert_awaited_once_with(
            session=session, from_date=from_date, to_date=to_date
        )
        assert result.total_spend_usd == Decimal("2.51")
        assert result.token_spend_usd == Decimal("2.00")
        assert result.transcription_spend_usd == Decimal("0.51")
        assert result.transcription_duration_seconds == Decimal("660")
        assert [t.model_id for t in result.transcriptions] == ["large", "small"]

    async def test_returns_zeros_when_no_usage(
        self, session, monkeypatch, select_transcriptions
    ):
        monkeypatch.setattr(aggregate, "select_total_spend", AsyncMock(return_value=[]))

        result = await aggregate.admin_get_aggregate_spend_summary(
            period=SpendPeriod.CURRENT_MONTH, session=session
        )

        assert result.total_spend_usd == Decimal("0")
        assert result.token_spend_usd == Decimal("0")
        assert result.total_token_count == 0
        assert result.models == []
        assert result.transcription_spend_usd == Decimal("0")
        assert result.transcription_duration_seconds == Decimal("0")
        assert result.transcriptions == []


@pytest.mark.asyncio
class TestAdminGetUserSpendSummary:
    @pytest.fixture
    def user_exists(self, monkeypatch):
        mock = AsyncMock(return_value=object())
        monkeypatch.setattr(per_user, "select_user_person_record_by_user_id", mock)
        return mock

    @pytest.fixture
    def select_limit(self, monkeypatch):
        mock = AsyncMock(
            return_value=UserSpendLimit(
                user_id=USER_ID, has_limit=True, spend_limit_usd=Decimal("20")
            )
        )
        monkeypatch.setattr(per_user, "select_user_spend_limit_by_user_id", mock)
        return mock

    @pytest.fixture
    def select_spend(self, monkeypatch):
        mock = AsyncMock(return_value=[])
        monkeypatch.setattr(per_user, "select_total_spend", mock)
        return mock

    @pytest.fixture
    def select_transcriptions(self, monkeypatch):
        mock = AsyncMock(return_value=[])
        monkeypatch.setattr(per_user, "select_total_transcription_spend", mock)
        return mock

    async def test_returns_user_usage_and_limit(
        self, session, user_exists, select_limit, select_spend, select_transcriptions
    ):
        select_spend.return_value = [usage("a", "2.00", 5), usage("b", "3.00", 7)]
        select_transcriptions.return_value = [transcription("t", "0.25", "120")]

        result = await per_user.admin_get_user_spend_summary(
            user_id=USER_ID, period=SpendPeriod.CURRENT_MONTH, session=session
        )

        from_date, to_date = resolve_period(SpendPeriod.CURRENT_MONTH)
        select_spend.assert_awaited_once_with(
            session=session, from_date=from_date, to_date=to_date, user_id=USER_ID
        )
        select_transcriptions.assert_awaited_once_with(
            session=session, from_date=from_date, to_date=to_date, user_id=USER_ID
        )
        assert result.user_id == USER_ID
        assert result.limit == SpendLimitRead(
            spend_limit_usd=Decimal("20"), has_limit=True
        )
        assert result.total_spend_usd == Decimal("5.25")
        assert result.token_spend_usd == Decimal("5.00")
        assert result.total_token_count == 12
        assert [m.model_name for m in result.models] == ["b", "a"]
        assert result.transcription_spend_usd == Decimal("0.25")
        assert result.transcription_duration_seconds == Decimal("120")
        assert [t.model_id for t in result.transcriptions] == ["t"]

    async def test_raises_404_when_user_does_not_exist(
        self, session, monkeypatch, select_limit, select_spend, select_transcriptions
    ):
        monkeypatch.setattr(
            per_user,
            "select_user_person_record_by_user_id",
            AsyncMock(side_effect=UserNotFoundError(user_id=USER_ID)),
        )

        with pytest.raises(HTTPException) as exc:
            await per_user.admin_get_user_spend_summary(
                user_id=USER_ID, period=SpendPeriod.CURRENT_MONTH, session=session
            )

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        select_limit.assert_not_awaited()
        select_spend.assert_not_awaited()
        select_transcriptions.assert_not_awaited()
