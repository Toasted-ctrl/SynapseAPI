import uuid

import pytest
from db_helpers import make_session, params, row

from database.model_sampling import (
    ModelSamplingValue,
    ModelSamplingValueConflictError,
    insert_model_sampling_value_by_model_uuid,
    select_model_sampling_values_by_model_uuid,
)
from database.schemas.provider_models_sampling import ProviderModelSamplingSchema

pytestmark = pytest.mark.asyncio

MODEL_ID = uuid.uuid4()


class TestSelectModelSamplingValuesByModelUuid:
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
        session.refresh.assert_awaited_once_with(added)
        assert result == ModelSamplingValue(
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

    async def test_duplicate_check_filters_by_model_id_and_name(self):
        session = make_session(execute=[None])

        await insert_model_sampling_value_by_model_uuid(
            model_id=MODEL_ID, session=session, name="temperature", is_supported=True
        )

        call = session.execute.await_args
        sql = str(call.args[0])
        assert "provider_models_sampling.model_id" in sql
        assert "provider_models_sampling.name" in sql
        assert params(call) == [MODEL_ID, "temperature"]

    async def test_raises_when_value_already_exists(self):
        session = make_session(
            execute=[row(model_id=MODEL_ID, name="temperature", is_supported=True)]
        )

        with pytest.raises(ModelSamplingValueConflictError, match="temperature"):
            await insert_model_sampling_value_by_model_uuid(
                model_id=MODEL_ID,
                session=session,
                name="temperature",
                is_supported=False,
            )

        assert session.added == []
        session.flush.assert_not_awaited()

    async def test_conflict_error_is_value_error(self):
        assert issubclass(ModelSamplingValueConflictError, ValueError)
