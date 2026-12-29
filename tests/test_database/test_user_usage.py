import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from db_helpers import (
    FOREIGN_KEY_VIOLATION,
    integrity_error,
    make_session,
    params,
    row,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError

from database.schemas.user_spend_limit import UserSpendLimitSchema
from database.user_usage import (
    USER_SPEND_LIMITS_PK,
    ModelUsageSummary,
    TranscriptionUsageSummary,
    UserSpendLimit,
    UserSpendLimitConflictError,
    UserSpendLimitNotFoundError,
    UserSpendSummary,
    insert_user_spend_limit_by_user_id,
    select_total_spend,
    select_total_transcription_spend,
    select_user_spend_limit_by_user_id,
    select_user_spend_within_period,
    update_user_spend_limit_by_user_id,
)

USER_ID = uuid.uuid4()
OTHER_USER_ID = uuid.uuid4()
PROVIDER_ID = uuid.uuid4()
FROM_DATE = datetime(2025, 1, 1, tzinfo=UTC)
TO_DATE = FROM_DATE + timedelta(days=30)

pytestmark = pytest.mark.asyncio


def transcription_row(**overrides):
    values = dict(
        provider_id=PROVIDER_ID,
        provider_name="OpenAI",
        model_id="gpt-transcribe",
        transcription_count=3,
        total_duration_seconds=Decimal("90"),
        total_spend_usd=Decimal("0.00675"),
    )
    values.update(overrides)
    return row(**values)


class TestSelectUserSpendWithinPeriod:
    async def test_returns_summed_total_for_period(self):
        session = make_session(
            execute=[
                row(
                    total_spend_usd=Decimal("12.34"),
                    input_token_count=100,
                    cache_read_token_count=20,
                    output_token_count=50,
                ),
                [transcription_row()],
            ]
        )

        result = await select_user_spend_within_period(
            session=session, from_date=FROM_DATE, to_date=TO_DATE, user_id=USER_ID
        )

        assert result == UserSpendSummary(
            user_id=USER_ID,
            from_date=FROM_DATE,
            to_date=TO_DATE,
            total_spend_usd=Decimal("12.34675"),
            token_spend_usd=Decimal("12.34"),
            input_token_count=100,
            cache_read_token_count=20,
            output_token_count=50,
            total_token_count=170,
            transcription_duration_seconds=Decimal("90"),
            transcription_spend_usd=Decimal("0.00675"),
        )

    async def test_sums_transcriptions_across_models(self):
        session = make_session(
            execute=[
                row(
                    total_spend_usd=Decimal("1"),
                    input_token_count=0,
                    cache_read_token_count=0,
                    output_token_count=0,
                ),
                [
                    transcription_row(),
                    transcription_row(
                        model_id="other-model",
                        total_duration_seconds=Decimal("30"),
                        total_spend_usd=Decimal("0.01"),
                    ),
                ],
            ]
        )

        result = await select_user_spend_within_period(
            session=session, from_date=FROM_DATE, to_date=TO_DATE, user_id=USER_ID
        )

        assert result.transcription_duration_seconds == Decimal("120")
        assert result.transcription_spend_usd == Decimal("0.01675")
        assert result.token_spend_usd == Decimal("1")
        assert result.total_spend_usd == Decimal("1.01675")

    async def test_returns_zero_when_nothing_in_period(self):
        session = make_session(
            execute=[
                row(
                    total_spend_usd=None,
                    input_token_count=None,
                    cache_read_token_count=None,
                    output_token_count=None,
                ),
                [],
            ]
        )

        result = await select_user_spend_within_period(
            session=session, from_date=FROM_DATE, to_date=TO_DATE, user_id=USER_ID
        )

        assert result.total_spend_usd == Decimal("0")
        assert result.token_spend_usd == Decimal("0")
        assert result.total_token_count == 0
        assert result.transcription_duration_seconds == Decimal("0")
        assert result.transcription_spend_usd == Decimal("0")

    async def test_filters_by_user_and_half_open_date_range(self):
        session = make_session(
            execute=[
                row(
                    total_spend_usd=Decimal("1.00"),
                    input_token_count=1,
                    cache_read_token_count=0,
                    output_token_count=2,
                ),
                [],
            ]
        )

        await select_user_spend_within_period(
            session=session, from_date=FROM_DATE, to_date=TO_DATE, user_id=USER_ID
        )

        for call in session.execute.call_args_list:
            bound = params(call)
            assert USER_ID in bound
            assert FROM_DATE in bound
            assert TO_DATE in bound
            assert OTHER_USER_ID not in bound


class TestInsertUserSpendLimitByUserId:
    async def test_inserts_and_returns_spend_limit(self):
        session = make_session()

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
        session.refresh.assert_not_awaited()
        session.execute.assert_not_awaited()

    async def test_supports_unlimited_limit(self):
        session = make_session()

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
        session = make_session()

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
        session = make_session()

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
        session = make_session()
        session.flush.side_effect = integrity_error(constraint=USER_SPEND_LIMITS_PK)

        with pytest.raises(UserSpendLimitConflictError, match=str(USER_ID)) as exc:
            await insert_user_spend_limit_by_user_id(
                session=session,
                user_id=USER_ID,
                spend_limit_usd=Decimal("200"),
                has_limit=True,
            )

        assert exc.value.user_id == USER_ID

    async def test_reraises_other_integrity_errors(self):
        session = make_session()
        session.flush.side_effect = integrity_error(sqlstate=FOREIGN_KEY_VIOLATION)

        with pytest.raises(IntegrityError):
            await insert_user_spend_limit_by_user_id(
                session=session,
                user_id=USER_ID,
                spend_limit_usd=Decimal("1"),
                has_limit=True,
            )


class TestUpdateUserSpendLimitByUserId:
    def updated_limit(self, **overrides) -> UserSpendLimitSchema:
        values = dict(user_id=USER_ID, has_limit=True, spend_limit_usd=Decimal("10"))
        return UserSpendLimitSchema(**{**values, **overrides})

    async def test_updates_in_one_statement_and_returns_spend_limit(self):
        updated = self.updated_limit(has_limit=False, spend_limit_usd=Decimal("200"))
        session = make_session(execute=[None, updated])

        result = await update_user_spend_limit_by_user_id(
            session=session,
            user_id=USER_ID,
            spend_limit_usd=Decimal("200"),
            has_limit=False,
        )

        assert result == UserSpendLimit(
            user_id=USER_ID, has_limit=False, spend_limit_usd=Decimal("200")
        )
        statement = session.execute.await_args.args[0]
        sql = str(statement.compile(dialect=postgresql.dialect()))
        assert sql.startswith("UPDATE user_spend_limits SET")
        assert "RETURNING" in sql
        assert USER_ID in params(session.execute.await_args)
        assert session.execute.await_count == 2
        session.refresh.assert_not_awaited()

    @pytest.mark.parametrize("admin_id", [OTHER_USER_ID, None])
    async def test_passes_admin_to_the_audit_trigger(self, admin_id):
        session = make_session(execute=[None, self.updated_limit()])

        await update_user_spend_limit_by_user_id(
            session=session, user_id=USER_ID, has_limit=True, updated_by=admin_id
        )

        audit, update = session.execute.await_args_list
        assert params(audit) == ["app.admin_id", str(admin_id or ""), True]
        # The trigger sets updated_by, and would overwrite a value set here.
        assert "updated_by" not in update.args[0].compile().params

    async def test_updates_only_given_fields(self):
        session = make_session(execute=[None, self.updated_limit()])

        await update_user_spend_limit_by_user_id(
            session=session, user_id=USER_ID, spend_limit_usd=Decimal("0")
        )

        bound = session.execute.await_args.args[0].compile().params
        assert bound["spend_limit_usd"] == Decimal("0")
        assert "has_limit" not in bound

    async def test_only_reads_when_no_fields_given(self):
        session = make_session(execute=[self.updated_limit()])

        result = await update_user_spend_limit_by_user_id(
            session=session, user_id=USER_ID, updated_by=OTHER_USER_ID
        )

        assert result.spend_limit_usd == Decimal("10")
        session.execute.assert_awaited_once()

    @pytest.mark.parametrize(
        ("fields", "rows"), [({"has_limit": False}, [None, None]), ({}, [None])]
    )
    async def test_raises_not_found_when_no_limit_configured(self, fields, rows):
        session = make_session(execute=rows)

        with pytest.raises(UserSpendLimitNotFoundError, match=str(USER_ID)):
            await update_user_spend_limit_by_user_id(
                session=session, user_id=USER_ID, **fields
            )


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


class TestSelectTotalTranscriptionSpend:
    async def test_returns_per_model_summary(self):
        session = make_session(execute=[[transcription_row()]])

        result = await select_total_transcription_spend(
            session=session, from_date=FROM_DATE, to_date=TO_DATE
        )

        assert result == [
            TranscriptionUsageSummary(
                provider_id=PROVIDER_ID,
                provider_name="OpenAI",
                model_id="gpt-transcribe",
                transcription_count=3,
                total_duration_seconds=Decimal("90"),
                total_spend_usd=Decimal("0.00675"),
            )
        ]

    async def test_returns_empty_list_when_no_transcriptions_in_period(self):
        session = make_session(execute=[[]])

        result = await select_total_transcription_spend(
            session=session, from_date=FROM_DATE, to_date=TO_DATE
        )

        assert result == []

    async def test_does_not_filter_by_user_when_user_id_omitted(self):
        session = make_session(execute=[[]])

        await select_total_transcription_spend(
            session=session, from_date=FROM_DATE, to_date=TO_DATE
        )

        bound = params(session.execute.call_args)
        assert FROM_DATE in bound
        assert TO_DATE in bound
        assert USER_ID not in bound

    async def test_filters_by_user_when_user_id_given(self):
        session = make_session(execute=[[]])

        await select_total_transcription_spend(
            session=session, from_date=FROM_DATE, to_date=TO_DATE, user_id=USER_ID
        )

        bound = params(session.execute.call_args)
        assert USER_ID in bound
        assert OTHER_USER_ID not in bound
        assert FROM_DATE in bound
        assert TO_DATE in bound

    async def test_filters_on_transcription_usage_user_id(self):
        session = make_session(execute=[[]])

        await select_total_transcription_spend(
            session=session, from_date=FROM_DATE, to_date=TO_DATE, user_id=USER_ID
        )

        sql = str(
            session.execute.call_args.args[0].compile(dialect=postgresql.dialect())
        )
        assert "transcription_usage.user_id = " in sql
        assert "transcription_records" not in sql
