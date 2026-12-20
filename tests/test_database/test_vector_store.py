import uuid

import pytest
from db_helpers import (
    CHECK_VIOLATION,
    FOREIGN_KEY_VIOLATION,
    integrity_error,
    make_session,
    row,
)
from sqlalchemy.exc import IntegrityError

from database.schemas.vector_store import VectorStoreSchema
from database.schemas.vector_store_collections import VectorStoreCollectionSchema
from database.vector_store import (
    VectorStoreAlreadyExistsError,
    VectorStoreCollectionAlreadyExistsError,
    VectorStoreCollectionNotFoundError,
    VectorStoreCollectionRecord,
    VectorStoreConfig,
    VectorStoreRecord,
    insert_vector_store_collection_record,
    insert_vector_store_settings_record,
    select_vector_store_config_by_scope,
)
from vs.get_vs import VectorStore

pytestmark = pytest.mark.asyncio


def _config_row(**overrides):
    """A row as returned by the collection + Vector Store join."""
    values = {
        "name": "test_collection",
        "embedding_dimensions": 1536,
        "embedding_provider": "openai",
        "embedding_model": "text-embedding-3-small",
        "embedding_encrypted_api_key": "encrypted_key_123",
        "scope": "test_scope",
        "required_metadata": ["filter1", "filter2"],
        "encrypted_api_key": "encrypted_vs_key",
        "vendor": "qdrant",
        "base_url": "http://localhost",
        "port": 6333,
    }
    values.update(overrides)
    return row(**values)


class TestSelectVectorStoreConfigByScope:
    async def test_returns_config(self):
        session = make_session(execute=[_config_row()])

        result = await select_vector_store_config_by_scope("test_scope", session)

        assert result == VectorStoreConfig(
            vs_collection_name="test_collection",
            vs_encrypted_api_key="encrypted_vs_key",
            vs_vendor=VectorStore.QDRANT,
            vs_base_url="http://localhost",
            vs_port=6333,
            embedding_dimensions=1536,
            embedding_provider="openai",
            embedding_model="text-embedding-3-small",
            embedding_encrypted_api_key="encrypted_key_123",
            scope="test_scope",
            required_metadata=["filter1", "filter2"],
        )

    async def test_raises_when_no_collection_for_scope(self):
        session = make_session(execute=[None])

        with pytest.raises(VectorStoreCollectionNotFoundError) as exc:
            await select_vector_store_config_by_scope("nonexistent", session)

        assert exc.value.scope == "nonexistent"
        assert str(exc.value) == (
            "Vector Store collection with scope 'nonexistent' does not exist"
        )

    async def test_empty_filters(self):
        session = make_session(execute=[_config_row(required_metadata=[])])

        result = await select_vector_store_config_by_scope("test_scope", session)

        assert result.required_metadata == []

    async def test_null_port_and_api_key(self):
        session = make_session(execute=[_config_row(port=None, encrypted_api_key=None)])

        result = await select_vector_store_config_by_scope("test_scope", session)

        assert result.vs_port is None
        assert result.vs_encrypted_api_key is None

    async def test_single_joined_query_filtered_by_scope(self):
        session = make_session(execute=[_config_row()])

        await select_vector_store_config_by_scope("test_scope", session)

        session.execute.assert_awaited_once()
        stmt = session.execute.await_args.args[0]
        sql = str(stmt.compile())
        assert "JOIN vector_store_settings ON" in sql
        assert "FROM vector_store_collections" in sql
        assert list(stmt.compile().params.values()) == ["test_scope"]


class TestInsertVectorStoreSettingsRecord:
    async def test_inserts_without_existence_check(self):
        session = make_session()
        vs_id = uuid.uuid4()

        result = await insert_vector_store_settings_record(
            session=session,
            vendor="qdrant",
            base_url="http://localhost",
            id=vs_id,
            encrypted_api_key="enc",
            port=6333,
        )

        assert result == VectorStoreRecord(
            id=vs_id,
            encrypted_api_key="enc",
            vendor="qdrant",
            base_url="http://localhost",
            port=6333,
        )
        (added,) = session.added
        assert isinstance(added, VectorStoreSchema)
        session.execute.assert_not_awaited()
        session.refresh.assert_not_awaited()
        session.flush.assert_awaited_once()

    async def test_unique_violation_raises_already_exists(self):
        session = make_session()
        session.flush.side_effect = integrity_error()

        with pytest.raises(VectorStoreAlreadyExistsError) as exc:
            await insert_vector_store_settings_record(
                session=session, vendor="qdrant", base_url="http://localhost"
            )

        assert exc.value.vendor == "qdrant"
        assert exc.value.base_url == "http://localhost"
        assert isinstance(exc.value.__cause__, IntegrityError)

    async def test_reraises_other_integrity_errors(self):
        session = make_session()
        session.flush.side_effect = integrity_error(
            CHECK_VIOLATION, "check_vector_store_settings_vendor"
        )

        with pytest.raises(IntegrityError):
            await insert_vector_store_settings_record(
                session=session, vendor="weaviate", base_url="http://localhost"
            )


class TestInsertVectorStoreCollectionRecord:
    async def _insert(self, session, **overrides):
        kwargs = {
            "session": session,
            "name": "col",
            "vector_store_id": uuid.uuid4(),
            "embedding_provider": "Mistral",
            "embedding_model": "mistral-embed",
            "embedding_dimensions": 1024,
            "embedding_encrypted_api_key": "enc",
            "scope": "user_vs_files",
        }
        kwargs.update(overrides)
        return await insert_vector_store_collection_record(**kwargs)

    async def test_inserts_without_existence_check(self):
        session = make_session()
        col_id = uuid.uuid4()
        vs_id = uuid.uuid4()

        result = await self._insert(
            session, id=col_id, vector_store_id=vs_id, required_metadata=["user-id"]
        )

        assert result == VectorStoreCollectionRecord(
            id=col_id,
            name="col",
            vector_store_id=vs_id,
            embedding_provider="Mistral",
            embedding_model="mistral-embed",
            embedding_dimensions=1024,
            embedding_encrypted_api_key="enc",
            scope="user_vs_files",
            required_metadata=["user-id"],
        )
        (added,) = session.added
        assert isinstance(added, VectorStoreCollectionSchema)
        session.execute.assert_not_awaited()
        session.refresh.assert_not_awaited()

    async def test_required_metadata_default_to_empty_list(self):
        session = make_session()

        result = await self._insert(session)

        assert result.required_metadata == []

    async def test_unique_violation_raises_already_exists(self):
        session = make_session()
        session.flush.side_effect = integrity_error(
            constraint="uq_vector_store_collections_scope"
        )

        with pytest.raises(VectorStoreCollectionAlreadyExistsError) as exc:
            await self._insert(session)

        assert exc.value.name == "col"
        assert exc.value.scope == "user_vs_files"
        assert isinstance(exc.value.__cause__, IntegrityError)

    async def test_reraises_unknown_vector_store(self):
        session = make_session()
        session.flush.side_effect = integrity_error(FOREIGN_KEY_VIOLATION)

        with pytest.raises(IntegrityError):
            await self._insert(session)
