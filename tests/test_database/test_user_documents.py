import uuid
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

from database.schemas.user_documents import UserDocumentSchema
from database.user_documents import (
    USER_DOCUMENTS_NAME_SCOPE_USER_UQ,
    UserDocumentConflictError,
    UserDocumentNotFoundError,
    UserDocumentRecord,
    delete_user_document_by_document_id,
    insert_user_document,
    select_user_documents_by_scope,
    update_user_document_name,
)
from database.vector_store import VectorStoreConfig

pytestmark = pytest.mark.asyncio


class TestInsertUserDocument:
    async def test_inserts_and_returns_document_id(self):
        user_id = uuid.uuid4()
        session = make_session()

        result = await insert_user_document(
            session=session, user_id=user_id, name="cv.pdf", scope="user_vs_files"
        )

        [added] = session.added
        assert isinstance(added, UserDocumentSchema)
        assert (added.user_id, added.name, added.scope) == (
            user_id,
            "cv.pdf",
            "user_vs_files",
        )
        session.flush.assert_awaited_once()
        assert result == added.id

    async def test_does_not_query_before_inserting(self):
        """Uniqueness is left to the database constraint: one round trip, no race."""
        session = make_session()

        await insert_user_document(
            session=session, user_id=uuid.uuid4(), name="cv.pdf", scope="x"
        )

        session.scalars.assert_not_awaited()
        session.scalar.assert_not_awaited()
        session.execute.assert_not_awaited()

    async def test_raises_conflict_on_unique_violation(self):
        user_id = uuid.uuid4()
        session = make_session()
        session.flush.side_effect = integrity_error(
            constraint=USER_DOCUMENTS_NAME_SCOPE_USER_UQ
        )

        with pytest.raises(UserDocumentConflictError) as exc_info:
            await insert_user_document(
                session=session, user_id=user_id, name="cv.pdf", scope="user_vs_files"
            )

        err = exc_info.value
        assert (err.user_id, err.name, err.scope) == (
            user_id,
            "cv.pdf",
            "user_vs_files",
        )
        assert isinstance(err.__cause__, IntegrityError)

    async def test_reraises_unique_violation_on_other_constraint(self):
        session = make_session()
        session.flush.side_effect = integrity_error(constraint="some_other_uq")

        with pytest.raises(IntegrityError):
            await insert_user_document(
                session=session, user_id=uuid.uuid4(), name="cv.pdf", scope="x"
            )

    async def test_reraises_other_integrity_errors(self):
        session = make_session()
        session.flush.side_effect = integrity_error(
            FOREIGN_KEY_VIOLATION, constraint=USER_DOCUMENTS_NAME_SCOPE_USER_UQ
        )

        with pytest.raises(IntegrityError) as exc_info:
            await insert_user_document(
                session=session, user_id=uuid.uuid4(), name="cv.pdf", scope="x"
            )

        assert not isinstance(exc_info.value, UserDocumentConflictError)


class TestSelectUserDocumentsByScope:
    async def test_returns_records_with_id_and_name(self):
        a, b = uuid.uuid4(), uuid.uuid4()
        user_id = uuid.uuid4()
        session = make_session(
            execute=[[row(id=a, name="one.pdf"), row(id=b, name="two.pdf")]]
        )

        result = await select_user_documents_by_scope(
            session=session, user_id=user_id, scope="user_vs_files"
        )

        assert result == [
            UserDocumentRecord(document_id=a, document_name="one.pdf"),
            UserDocumentRecord(document_id=b, document_name="two.pdf"),
        ]
        assert params(session.execute.await_args) == [user_id, "user_vs_files"]

    async def test_selects_only_id_and_name(self):
        session = make_session(execute=[[]])

        await select_user_documents_by_scope(
            session=session, user_id=uuid.uuid4(), scope="x"
        )

        stmt = session.execute.await_args.args[0]
        assert [c.name for c in stmt.selected_columns] == ["id", "name"]

    async def test_returns_empty_list(self):
        session = make_session(execute=[[]])

        assert (
            await select_user_documents_by_scope(
                session=session, user_id=uuid.uuid4(), scope="x"
            )
            == []
        )


class TestDeleteUserDocumentByDocumentId:
    @pytest.fixture
    def qdrant(self, monkeypatch):
        vscf = VectorStoreConfig(
            vs_collection_name="files",
            vs_encrypted_api_key="enc:qdrant",
            vs_vendor="qdrant",
            vs_base_url="http://qdrant",
            vs_port=6333,
            embedding_dimensions=768,
            embedding_provider="Ollama",
            embedding_model="nomic-embed-text",
            embedding_encrypted_api_key="enc:e",
            scope="user_vs_files",
            required_metadata=[],
        )
        settings = AsyncMock(return_value=vscf)
        delete = AsyncMock()
        monkeypatch.setattr(
            "database.user_documents.select_vector_store_config_by_scope", settings
        )
        monkeypatch.setattr(
            "database.user_documents.delete_document_from_qdrant_by_user_document_id",
            delete,
        )
        return settings, delete

    @pytest.mark.parametrize("scope", ["user_vs_files", "user_vs_memories"])
    async def test_deletes_from_db_and_qdrant(self, qdrant, scope):
        settings, delete = qdrant
        user_id, doc_id = uuid.uuid4(), uuid.uuid4()
        doc = row(id=doc_id, scope=scope)
        session = make_session(scalar=[doc])

        result = await delete_user_document_by_document_id(
            session=session, user_id=user_id, document_id=doc_id
        )

        assert result == doc_id
        assert session.delete.await_count == 1
        assert session.flush.await_count == 1
        settings.assert_awaited_once_with(scope=scope, session=session)
        delete.assert_awaited_once_with(
            user_id=user_id,
            user_document_id=doc_id,
            collection_name="files",
            url="http://qdrant",
            port=6333,
            encrypted_api_key="enc:qdrant",
        )

    async def test_only_deletes_documents_owned_by_user(self, qdrant):
        user_id, doc_id = uuid.uuid4(), uuid.uuid4()
        session = make_session(scalar=[None])

        with pytest.raises(UserDocumentNotFoundError):
            await delete_user_document_by_document_id(
                session=session, user_id=user_id, document_id=doc_id
            )

        assert params(session.scalar.await_args) == [user_id, doc_id]

    async def test_raises_not_found_when_missing(self, qdrant):
        _, delete = qdrant
        session = make_session(scalar=[None])

        with pytest.raises(UserDocumentNotFoundError):
            await delete_user_document_by_document_id(
                session=session, user_id=uuid.uuid4(), document_id=uuid.uuid4()
            )

        session.delete.assert_not_awaited()
        delete.assert_not_awaited()

    async def test_skips_qdrant_for_non_vector_scopes(self, qdrant):
        settings, delete = qdrant
        doc_id = uuid.uuid4()
        session = make_session(scalar=[row(id=doc_id, scope="other")])

        result = await delete_user_document_by_document_id(
            session=session, user_id=uuid.uuid4(), document_id=doc_id
        )

        assert result == doc_id
        assert session.delete.await_count == 1
        assert session.flush.await_count == 1
        settings.assert_not_awaited()
        delete.assert_not_awaited()

    @pytest.mark.parametrize(
        "scope", ["user_vs_skills", "user_vs_files", "user_vs_memories", "other"]
    )
    async def test_only_deletes_the_document_row(self, qdrant, scope):
        """The user_skills row of a user_vs_skills document is removed by the
        database's ON DELETE CASCADE, so no extra statement is sent."""
        doc_id = uuid.uuid4()
        doc = row(id=doc_id, scope=scope)
        session = make_session(scalar=[doc])

        await delete_user_document_by_document_id(
            session=session, user_id=uuid.uuid4(), document_id=doc_id
        )

        session.delete.assert_awaited_once_with(doc)
        session.execute.assert_not_awaited()


class TestUpdateUserDocumentName:
    async def test_raises_not_found_when_nothing_is_updated(self):
        document_id = uuid.uuid4()
        session = make_session(execute=[None])

        with pytest.raises(UserDocumentNotFoundError) as exc:
            await update_user_document_name(
                session=session,
                user_id=uuid.uuid4(),
                document_id=document_id,
                name="new",
                scope="user_vs_skills",
            )

        assert exc.value.document_id == document_id

    async def test_reraises_other_integrity_errors(self):
        session = make_session()
        session.execute.side_effect = integrity_error(constraint="other")

        with pytest.raises(IntegrityError):
            await update_user_document_name(
                session=session,
                user_id=uuid.uuid4(),
                document_id=uuid.uuid4(),
                name="new",
                scope="user_vs_skills",
            )
