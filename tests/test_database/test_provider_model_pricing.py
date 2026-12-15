import uuid
from datetime import datetime
from decimal import Decimal

import pytest
from db_helpers import make_session, params, row

from database.provider_model_pricing import (
    ModelPricingConflictError,
    ModelPricingNotFoundError,
    ModelPricingRecord,
    insert_model_pricing_by_model_uuid,
    select_model_pricing_by_model_uuid,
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
        session.refresh.assert_awaited_once_with(added)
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

    async def test_duplicate_check_filters_by_model_id(self):
        session = make_session(execute=[None])

        await insert_model_pricing_by_model_uuid(
            model_uuid=MODEL_ID, session=session, currency_code="USD"
        )

        sql = str(session.execute.await_args.args[0])
        assert "provider_models_pricing.model_id" in sql
        assert params(session.execute.await_args) == [MODEL_ID]

    async def test_raises_when_pricing_already_exists(self):
        session = make_session(execute=[row(model_id=MODEL_ID)])

        with pytest.raises(ModelPricingConflictError, match=str(MODEL_ID)):
            await insert_model_pricing_by_model_uuid(
                model_uuid=MODEL_ID, session=session, currency_code="USD"
            )

        assert session.added == []
        session.flush.assert_not_awaited()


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
