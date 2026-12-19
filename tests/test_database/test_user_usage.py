import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from db_helpers import make_session, params, row

from database.schemas.user_spend_limit import UserSpendLimitSchema
from database.user_usage import (
    ModelUsageSummary,
    UserSpendLimit,
    UserSpendLimitConflictError,
    UserSpendLimitNotFoundError,
    UserSpendSummary,
    insert_user_spend_limit_by_user_id,
    select_total_spend,
    select_user_spend_limit_by_user_id,
    select_user_spend_within_period,
    update_user_spend_limit_by_user_id,
)

USER_ID = uuid.uuid4()
OTHER_USER_ID = uuid.uuid4()
FROM_DATE = datetime(2025, 1, 1, tzinfo=UTC)
TO_DATE = FROM_DATE + timedelta(days=30)

pytestmark = pytest.mark.asyncio


class TestSelectUserSpendWithinPeriod:
    async def test_returns_summed_total_for_period(self):
        session = make_session(
            execute=[
                row(
                    total_spend_usd=Decimal("12.34"),
                    input_token_count=100,
                    cache_read_token_count=20,
                    output_token_count=50,
                )
            ]
        )

        result = await select_user_spend_within_period(
            session=session, from_date=FROM_DATE, to_date=TO_DATE, user_id=USER_ID
        )

        assert result == UserSpendSummary(
            user_id=USER_ID,
            from_date=FROM_DATE,
            to_date=TO_DATE,
            total_spend_usd=Decimal("12.34"),
            input_token_count=100,
            cache_read_token_count=20,
            output_token_count=50,
            total_token_count=170,
        )
        assert result.total_token_count == 170

    async def test_returns_zero_when_no_runs_in_period(self):
        session = make_session(
            execute=[
                row(
                    total_spend_usd=None,
                    input_token_count=None,
                    cache_read_token_count=None,
                    output_token_count=None,
                )
            ]
        )

        result = await select_user_spend_within_period(
            session=session, from_date=FROM_DATE, to_date=TO_DATE, user_id=USER_ID
        )

        assert result.total_spend_usd == Decimal("0")
        assert result.total_token_count == 0

    async def test_filters_by_user_and_half_open_date_range(self):
        session = make_session(
            execute=[
                row(
                    total_spend_usd=Decimal("1.00"),
                    input_token_count=1,
                    cache_read_token_count=0,
                    output_token_count=2,
                )
            ]
        )

        await select_user_spend_within_period(
            session=session, from_date=FROM_DATE, to_date=TO_DATE, user_id=USER_ID
        )

        bound = params(session.execute.call_args)
        assert USER_ID in bound
        assert FROM_DATE in bound
        assert TO_DATE in bound
        assert OTHER_USER_ID not in bound


class TestInsertUserSpendLimitByUserId:
    async def test_inserts_and_returns_spend_limit(self):
        session = make_session(execute=[None])

        result = await insert_user_spend_limit_by_user_id(
            session=session,
            user_id=USER_ID,
            spend_limit_usd=Decimal("100.50"),
            has_limit=True,
        )

        assert result == UserSpendLimit(
            user_id=USER_ID, has_limit=True, spend_limit_usd=Decimal("100.50")
        )
        [added] = session.added
        assert isinstance(added, UserSpendLimitSchema)
        assert added.user_id == USER_ID
        assert added.has_limit is True
        assert added.spend_limit_usd == Decimal("100.50")
        session.flush.assert_awaited_once()
        session.refresh.assert_awaited_once_with(added)

    async def test_supports_unlimited_limit(self):
        session = make_session(execute=[None])

        result = await insert_user_spend_limit_by_user_id(
            session=session,
            user_id=USER_ID,
            spend_limit_usd=Decimal("0"),
            has_limit=False,
        )

        assert result.has_limit is False
        [added] = session.added
        assert added.has_limit is False

    async def test_records_created_by_admin(self):
        session = make_session(execute=[None])

        await insert_user_spend_limit_by_user_id(
            session=session,
            user_id=USER_ID,
            spend_limit_usd=Decimal("10"),
            has_limit=True,
            created_by=OTHER_USER_ID,
        )

        [added] = session.added
        assert added.created_by == OTHER_USER_ID
        assert added.updated_by == OTHER_USER_ID

    async def test_created_by_defaults_to_none(self):
        session = make_session(execute=[None])

        await insert_user_spend_limit_by_user_id(
            session=session,
            user_id=USER_ID,
            spend_limit_usd=Decimal("10"),
            has_limit=True,
        )

        [added] = session.added
        assert added.created_by is None
        assert added.updated_by is None

    async def test_raises_conflict_when_limit_already_exists(self):
        existing = row(user_id=USER_ID, has_limit=True, spend_limit_usd=Decimal("10"))
        session = make_session(execute=[existing])

        with pytest.raises(UserSpendLimitConflictError, match=str(USER_ID)):
            await insert_user_spend_limit_by_user_id(
                session=session,
                user_id=USER_ID,
                spend_limit_usd=Decimal("200"),
                has_limit=True,
            )

        session.add.assert_not_called()
        session.flush.assert_not_awaited()

    async def test_existence_check_filters_by_user_id(self):
        session = make_session(execute=[None])

        await insert_user_spend_limit_by_user_id(
            session=session,
            user_id=USER_ID,
            spend_limit_usd=Decimal("1"),
            has_limit=True,
        )

        assert USER_ID in params(session.execute.call_args)
        assert OTHER_USER_ID not in params(session.execute.call_args)


class TestUpdateUserSpendLimitByUserId:
    def existing_limit(self) -> UserSpendLimitSchema:
        return UserSpendLimitSchema(
            user_id=USER_ID, has_limit=True, spend_limit_usd=Decimal("10")
        )

    async def test_updates_and_returns_spend_limit(self):
        existing = self.existing_limit()
        session = make_session(execute=[existing])

        result = await update_user_spend_limit_by_user_id(
            session=session,
            user_id=USER_ID,
            spend_limit_usd=Decimal("200"),
            has_limit=False,
            updated_by=OTHER_USER_ID,
        )

        assert result == UserSpendLimit(
            user_id=USER_ID, has_limit=False, spend_limit_usd=Decimal("200")
        )
        assert existing.has_limit is False
        assert existing.spend_limit_usd == Decimal("200")
        assert existing.updated_by == OTHER_USER_ID
        session.flush.assert_awaited_once()
        session.refresh.assert_awaited_once_with(existing)

    async def test_partial_update_leaves_other_fields_unchanged(self):
        existing = self.existing_limit()
        session = make_session(execute=[existing])

        result = await update_user_spend_limit_by_user_id(
            session=session, user_id=USER_ID, spend_limit_usd=Decimal("99")
        )

        assert result == UserSpendLimit(
            user_id=USER_ID, has_limit=True, spend_limit_usd=Decimal("99")
        )
        assert existing.has_limit is True
        assert existing.updated_by is None

    async def test_raises_not_found_when_no_limit_configured(self):
        session = make_session(execute=[None])

        with pytest.raises(UserSpendLimitNotFoundError, match=str(USER_ID)):
            await update_user_spend_limit_by_user_id(
                session=session, user_id=USER_ID, spend_limit_usd=Decimal("200")
            )

        session.flush.assert_not_awaited()
        session.refresh.assert_not_awaited()

    async def test_select_filters_by_user_id(self):
        session = make_session(execute=[self.existing_limit()])

        await update_user_spend_limit_by_user_id(
            session=session, user_id=USER_ID, has_limit=False
        )

        assert USER_ID in params(session.execute.call_args)
        assert OTHER_USER_ID not in params(session.execute.call_args)


class TestSelectUserSpendLimitByUserId:
    async def test_returns_existing_limit_without_inserting(self):
        existing = row(user_id=USER_ID, has_limit=False, spend_limit_usd=Decimal("25"))
        session = make_session(execute=[existing])

        result = await select_user_spend_limit_by_user_id(
            session=session, user_id=USER_ID
        )

        assert result == UserSpendLimit(
            user_id=USER_ID, has_limit=False, spend_limit_usd=Decimal("25")
        )
        session.add.assert_not_called()

    async def test_returns_restricted_zero_limit_without_inserting_when_missing(self):
        session = make_session(execute=[None])

        result = await select_user_spend_limit_by_user_id(
            session=session, user_id=USER_ID
        )

        assert result == UserSpendLimit(
            user_id=USER_ID, has_limit=True, spend_limit_usd=Decimal("0")
        )
        session.add.assert_not_called()
        session.flush.assert_not_awaited()
        session.execute.assert_awaited_once()

    async def test_select_filters_by_user_id(self):
        session = make_session(execute=[None])

        await select_user_spend_limit_by_user_id(session=session, user_id=USER_ID)

        assert USER_ID in params(session.execute.call_args)
        assert OTHER_USER_ID not in params(session.execute.call_args)


class TestSelectTotalSpend:
    MODEL_UUID = uuid.uuid4()

    def model_row(self, **overrides):
        values = dict(
            model_uuid=self.MODEL_UUID,
            model_name="model-a",
            provider_name="provider-a",
            total_spend_usd=Decimal("3.50"),
            input_token_count=100,
            cache_read_token_count=10,
            output_token_count=40,
        )
        values.update(overrides)
        return row(**values)

    async def test_returns_per_model_summary(self):
        session = make_session(execute=[[self.model_row()]])

        result = await select_total_spend(
            session=session, from_date=FROM_DATE, to_date=TO_DATE
        )

        assert result == [
            ModelUsageSummary(
                model_uuid=self.MODEL_UUID,
                model_name="model-a",
                provider_name="provider-a",
                total_spend_usd=Decimal("3.50"),
                input_token_count=100,
                cache_read_token_count=10,
                output_token_count=40,
                total_token_count=150,
            )
        ]

    async def test_returns_empty_list_when_no_runs_in_period(self):
        session = make_session(execute=[[]])

        result = await select_total_spend(
            session=session, from_date=FROM_DATE, to_date=TO_DATE
        )

        assert result == []

    async def test_does_not_filter_by_user_when_user_id_omitted(self):
        session = make_session(execute=[[]])

        await select_total_spend(session=session, from_date=FROM_DATE, to_date=TO_DATE)

        bound = params(session.execute.call_args)
        assert FROM_DATE in bound
        assert TO_DATE in bound
        assert USER_ID not in bound

    async def test_filters_by_user_when_user_id_given(self):
        session = make_session(execute=[[]])

        await select_total_spend(
            session=session, from_date=FROM_DATE, to_date=TO_DATE, user_id=USER_ID
        )

        bound = params(session.execute.call_args)
        assert USER_ID in bound
        assert OTHER_USER_ID not in bound
        assert FROM_DATE in bound
        assert TO_DATE in bound
