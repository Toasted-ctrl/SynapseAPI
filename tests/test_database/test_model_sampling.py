import uuid
from unittest.mock import AsyncMock

import pytest
from db_helpers import FOREIGN_KEY_VIOLATION, integrity_error, make_session, params
from sqlalchemy.exc import IntegrityError

from database.model_sampling import (
    PROVIDER_MODEL_SAMPLING_PK,
    ModelSamplingRecord,
    ModelSamplingRecordConflictError,
    insert_model_sampling_value_by_model_uuid,
    select_model_sampling_values_by_model_uuid,
)
from database.schemas.provider_models_sampling import ProviderModelSamplingSchema

pytestmark = pytest.mark.asyncio

MODEL_ID = uuid.uuid4()


class TestSelectModelSamplingRecordByModelUuid:
    async def test_returns_supported_and_unsupported_values(self):
        session = make_session(execute=[[("temperature", True), ("top_k", False)]])

        result = await select_model_sampling_values_by_model_uuid(
            session=session, model_uuid=MODEL_ID
        )

        assert result == {"temperature": True, "top_k": False}

    async def test_returns_empty_dict_when_no_records(self):
        session = make_session(execute=[[]])

        result = await select_model_sampling_values_by_model_uuid(
            session=session, model_uuid=MODEL_ID
        )

        assert result == {}

    async def test_query_filters_by_model_uuid_only(self):
        session = make_session(execute=[[]])

        await select_model_sampling_values_by_model_uuid(
            session=session, model_uuid=MODEL_ID
        )

        call = session.execute.await_args
        where = str(call.args[0]).split("WHERE", 1)[1]
        assert "provider_models_sampling.model_id" in where
        assert "is_supported" not in where
        assert params(call) == [MODEL_ID]


class TestInsertModelSamplingValueByModelUuid:
    async def test_inserts_value_and_returns_record(self):
        session = make_session(execute=[None])

        result = await insert_model_sampling_value_by_model_uuid(
            model_id=MODEL_ID,
            session=session,
            name="temperature",
            is_supported=True,
        )

        [added] = session.added
        assert isinstance(added, ProviderModelSamplingSchema)
        assert added.model_id == MODEL_ID
        assert added.name == "temperature"
        assert added.is_supported is True
        session.flush.assert_awaited_once()
        assert result == ModelSamplingRecord(
            model_id=MODEL_ID, name="temperature", is_supported=True
        )

    async def test_inserts_unsupported_value(self):
        session = make_session(execute=[None])

        result = await insert_model_sampling_value_by_model_uuid(
            model_id=MODEL_ID, session=session, name="top_k", is_supported=False
        )

        [added] = session.added
        assert added.is_supported is False
        assert result.is_supported is False

    async def test_records_admin_in_audit_fields(self):
        admin_id = uuid.uuid4()
        session = make_session(execute=[None])

        await insert_model_sampling_value_by_model_uuid(
            model_id=MODEL_ID,
            session=session,
            name="temperature",
            is_supported=True,
            admin_id=admin_id,
        )

        [added] = session.added
        assert added.created_by == admin_id
        assert added.updated_by == admin_id

    async def test_leaves_audit_fields_empty_without_admin(self):
        session = make_session(execute=[None])

        await insert_model_sampling_value_by_model_uuid(
            model_id=MODEL_ID, session=session, name="temperature", is_supported=True
        )

        [added] = session.added
        assert added.created_by is None
        assert added.updated_by is None

    async def test_performs_no_existence_check_before_insert(self):
        session = make_session()

        await insert_model_sampling_value_by_model_uuid(
            model_id=MODEL_ID, session=session, name="temperature", is_supported=True
        )

        session.execute.assert_not_awaited()

    async def test_raises_conflict_when_value_already_exists(self):
        session = make_session()
        session.flush = AsyncMock(
            side_effect=integrity_error(constraint=PROVIDER_MODEL_SAMPLING_PK)
        )

        with pytest.raises(ModelSamplingRecordConflictError, match="temperature"):
            await insert_model_sampling_value_by_model_uuid(
                model_id=MODEL_ID,
                session=session,
                name="temperature",
                is_supported=False,
            )

        session.flush.assert_awaited_once()

    async def test_unique_violation_on_other_constraint_propagates(self):
        session = make_session()
        session.flush = AsyncMock(
            side_effect=integrity_error(constraint="some_other_constraint")
        )

        with pytest.raises(IntegrityError):
            await insert_model_sampling_value_by_model_uuid(
                model_id=MODEL_ID,
                session=session,
                name="temperature",
                is_supported=True,
            )

    async def test_foreign_key_violation_propagates(self):
        session = make_session()
        session.flush = AsyncMock(
            side_effect=integrity_error(sqlstate=FOREIGN_KEY_VIOLATION)
        )

        with pytest.raises(IntegrityError):
            await insert_model_sampling_value_by_model_uuid(
                model_id=MODEL_ID,
                session=session,
                name="temperature",
                is_supported=True,
                admin_id=uuid.uuid4(),
            )

    async def test_conflict_error_crafts_message_from_structured_args(self):
        error = ModelSamplingRecordConflictError(
            sampling_name="temperature", model_uuid=MODEL_ID
        )

        assert error.sampling_name == "temperature"
        assert error.model_uuid == MODEL_ID
        assert "temperature" in str(error)
        assert str(MODEL_ID) in str(error)
