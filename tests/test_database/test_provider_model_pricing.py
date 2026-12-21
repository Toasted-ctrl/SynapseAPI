import uuid
from datetime import datetime
from decimal import Decimal
from unittest.mock import AsyncMock

import pytest
from db_helpers import (
    FOREIGN_KEY_VIOLATION,
    integrity_error,
    make_session,
    params,
    row,
)
from sqlalchemy.exc import IntegrityError

from database.provider_model_pricing import (
    PROVIDER_MODEL_PRICING_PK,
    ModelPricingConflictError,
    ModelPricingNotFoundError,
    ModelPricingRecord,
    insert_model_pricing_by_model_uuid,
    select_model_pricing_by_model_uuid,
    update_model_pricing_by_model_uuid,
)
from database.schemas.provider_models_pricing import ProviderModelPricingSchema

pytestmark = pytest.mark.asyncio

MODEL_ID = uuid.uuid4()


class TestInsertModelPricingByModelId:
    async def test_inserts_pricing_and_returns_record(self):
        session = make_session(execute=[None])

        result = await insert_model_pricing_by_model_uuid(
            model_uuid=MODEL_ID,
            session=session,
            currency_code="USD",
            input_m_tok=Decimal("3.0"),
            cache_read_m_tok=Decimal("0.3"),
            output_m_tok=Decimal("15.0"),
        )

        [added] = session.added
        assert isinstance(added, ProviderModelPricingSchema)
        assert added.model_id == MODEL_ID
        assert added.input == Decimal("3.0")
        assert added.cache_read == Decimal("0.3")
        assert added.output == Decimal("15.0")
        assert added.currency_code == "USD"
        session.flush.assert_awaited_once()
        assert isinstance(result, ModelPricingRecord)
        assert result.model_id == MODEL_ID
        assert result.currency_code == "USD"
        assert result.input_m_tok == Decimal("3.0")
        assert result.cache_read_m_tok == Decimal("0.3")
        assert result.output_m_tok == Decimal("15.0")
        assert result.created_at is not None
        assert result.updated_at is not None

    async def test_allows_unpriced_fields(self):
        session = make_session(execute=[None])

        result = await insert_model_pricing_by_model_uuid(
            model_uuid=MODEL_ID, session=session, currency_code="EUR"
        )

        [added] = session.added
        assert added.input is None
        assert added.cache_read is None
        assert added.output is None
        assert result.input_m_tok is None
        assert result.cache_read_m_tok is None
        assert result.output_m_tok is None

    async def test_records_creating_user(self):
        user_id = uuid.uuid4()
        session = make_session(execute=[None])

        await insert_model_pricing_by_model_uuid(
            model_uuid=MODEL_ID,
            session=session,
            currency_code="USD",
            created_by=user_id,
        )

        [added] = session.added
        assert added.created_by == user_id
        assert added.updated_by == user_id

    async def test_leaves_audit_fields_to_database_without_user(self):
        session = make_session(execute=[None])

        await insert_model_pricing_by_model_uuid(
            model_uuid=MODEL_ID, session=session, currency_code="USD"
        )

        [added] = session.added
        assert added.created_by is None
        assert added.updated_by is None

    async def test_performs_no_existence_check_before_insert(self):
        session = make_session()

        await insert_model_pricing_by_model_uuid(
            model_uuid=MODEL_ID, session=session, currency_code="USD"
        )

        session.execute.assert_not_awaited()

    async def test_raises_conflict_when_pricing_already_exists(self):
        session = make_session()
        session.flush = AsyncMock(
            side_effect=integrity_error(constraint=PROVIDER_MODEL_PRICING_PK)
        )

        with pytest.raises(ModelPricingConflictError, match=str(MODEL_ID)):
            await insert_model_pricing_by_model_uuid(
                model_uuid=MODEL_ID, session=session, currency_code="USD"
            )

        session.flush.assert_awaited_once()

    async def test_unique_violation_on_other_constraint_propagates(self):
        session = make_session()
        session.flush = AsyncMock(
            side_effect=integrity_error(constraint="some_other_constraint")
        )

        with pytest.raises(IntegrityError):
            await insert_model_pricing_by_model_uuid(
                model_uuid=MODEL_ID, session=session, currency_code="USD"
            )

    async def test_foreign_key_violation_propagates(self):
        session = make_session()
        session.flush = AsyncMock(
            side_effect=integrity_error(sqlstate=FOREIGN_KEY_VIOLATION)
        )

        with pytest.raises(IntegrityError):
            await insert_model_pricing_by_model_uuid(
                model_uuid=MODEL_ID, session=session, currency_code="USD"
            )


class TestSelectModelPricingByModelUuid:
    async def test_returns_record_for_existing_pricing(self):
        created_at = datetime.now()
        updated_at = datetime.now()
        session = make_session(
            execute=[
                row(
                    model_id=MODEL_ID,
                    created_at=created_at,
                    updated_at=updated_at,
                    currency_code="USD",
                    input=Decimal("3.0"),
                    cache_read=Decimal("0.3"),
                    output=Decimal("15.0"),
                )
            ]
        )

        result = await select_model_pricing_by_model_uuid(session, MODEL_ID)

        assert isinstance(result, ModelPricingRecord)
        assert result.model_id == MODEL_ID
        assert result.created_at == created_at
        assert result.updated_at == updated_at
        assert result.currency_code == "USD"
        assert result.input_m_tok == Decimal("3.0")
        assert result.cache_read_m_tok == Decimal("0.3")
        assert result.output_m_tok == Decimal("15.0")

    async def test_maps_nullable_price_fields_to_none(self):
        session = make_session(
            execute=[
                row(
                    model_id=MODEL_ID,
                    created_at=datetime.now(),
                    updated_at=datetime.now(),
                    currency_code="EUR",
                    input=None,
                    cache_read=None,
                    output=None,
                )
            ]
        )

        result = await select_model_pricing_by_model_uuid(session, MODEL_ID)

        assert result.currency_code == "EUR"
        assert result.input_m_tok is None
        assert result.cache_read_m_tok is None
        assert result.output_m_tok is None

    async def test_filters_by_model_uuid(self):
        session = make_session(
            execute=[
                row(
                    model_id=MODEL_ID,
                    created_at=datetime.now(),
                    updated_at=datetime.now(),
                    currency_code="USD",
                    input=Decimal("3.0"),
                    cache_read=Decimal("0.3"),
                    output=Decimal("15.0"),
                )
            ]
        )

        await select_model_pricing_by_model_uuid(session, MODEL_ID)

        sql = str(session.execute.await_args.args[0])
        assert "provider_models_pricing.model_id" in sql
        assert params(session.execute.await_args) == [MODEL_ID]

    async def test_raises_when_pricing_not_found(self):
        session = make_session(execute=[None])

        with pytest.raises(ModelPricingNotFoundError, match=str(MODEL_ID)):
            await select_model_pricing_by_model_uuid(session, MODEL_ID)


class TestUpdateModelPricingByModelUuid:
    def _updated_row(self, **overrides):
        fields = {
            "model_id": MODEL_ID,
            "created_at": datetime.now(),
            "updated_at": datetime.now(),
            "currency_code": "USD",
            "input": Decimal("3.0"),
            "cache_read": Decimal("0.3"),
            "output": Decimal("15.0"),
        }
        return row(**{**fields, **overrides})

    async def test_updates_all_fields_and_returns_record(self):
        updated = self._updated_row()
        session = make_session(execute=[None, updated])

        result = await update_model_pricing_by_model_uuid(
            model_uuid=MODEL_ID,
            session=session,
            currency_code="USD",
            input_m_tok=Decimal("3.0"),
            cache_read_m_tok=Decimal("0.3"),
            output_m_tok=Decimal("15.0"),
        )

        assert result.model_id == MODEL_ID
        assert result.created_at == updated.created_at
        assert result.updated_at == updated.updated_at
        assert result.currency_code == "USD"
        assert result.input_m_tok == Decimal("3.0")
        assert result.cache_read_m_tok == Decimal("0.3")
        assert result.output_m_tok == Decimal("15.0")

    async def test_single_update_statement_with_returning(self):
        session = make_session(execute=[None, self._updated_row()])

        await update_model_pricing_by_model_uuid(
            model_uuid=MODEL_ID, session=session, currency_code="EUR"
        )

        assert session.execute.await_count == 2
        statement = session.execute.await_args_list[1].args[0]
        sql = str(statement)
        assert "UPDATE provider_models_pricing" in sql
        assert "RETURNING" in sql
        set_clause = sql.split("SET", 1)[1].split("WHERE", 1)[0]
        assert "updated_by" not in set_clause
        bound = statement.compile().params
        assert MODEL_ID in bound.values()
        assert bound["currency_code"] == "EUR"

    async def test_sets_audit_admin_before_updating(self):
        admin_id = uuid.uuid4()
        session = make_session(execute=[None, self._updated_row()])

        await update_model_pricing_by_model_uuid(
            model_uuid=MODEL_ID,
            session=session,
            currency_code="USD",
            updated_by=admin_id,
        )

        first_call = session.execute.await_args_list[0]
        assert "set_config" in str(first_call.args[0])
        assert str(admin_id) in params(first_call)

    async def test_none_prices_clear_fields(self):
        session = make_session(
            execute=[None, self._updated_row(input=None, cache_read=None, output=None)]
        )

        result = await update_model_pricing_by_model_uuid(
            model_uuid=MODEL_ID, session=session, currency_code="USD"
        )

        assert result.input_m_tok is None
        assert result.cache_read_m_tok is None
        assert result.output_m_tok is None
        bound = session.execute.await_args_list[1].args[0].compile().params
        assert bound["input"] is None
        assert bound["cache_read"] is None
        assert bound["output"] is None

    async def test_raises_when_pricing_not_found(self):
        session = make_session(execute=[None, None])

        with pytest.raises(ModelPricingNotFoundError, match=str(MODEL_ID)):
            await update_model_pricing_by_model_uuid(
                model_uuid=MODEL_ID, session=session, currency_code="USD"
            )


class TestModelPricingNotFoundError:
    async def test_crafts_message_from_structured_args(self):
        error = ModelPricingNotFoundError(model_uuid=MODEL_ID)

        assert error.model_uuid == MODEL_ID
        assert str(MODEL_ID) in str(error)
