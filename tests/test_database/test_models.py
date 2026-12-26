import uuid
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from db_helpers import (
    CHECK_VIOLATION,
    FOREIGN_KEY_VIOLATION,
    RESTRICT_VIOLATION,
    integrity_error,
    make_session,
    params,
    row,
)
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError

from database.provider_models import (
    ProviderModelConflictError,
    ProviderModelInUseError,
    ProviderModelNotFoundError,
    ProviderModelRecord,
    delete_provider_model,
    insert_provider_model,
    select_active_models_for_provider,
    select_provider_model_uuid_by_model_id,
    select_provider_models,
    update_provider_model,
)
from database.provider_records import ProviderNotFoundError
from database.schemas.provider_models import ProviderModelSchema

pytestmark = pytest.mark.asyncio

PROVIDER_ID = uuid.uuid4()


def _model_row(model_id="claude-opus-5-5", is_active=True, **kwargs):
    defaults = dict(
        id=uuid.uuid4(),
        provider_id=PROVIDER_ID,
        expertise="chat_completion",
        model_id=model_id,
        name="Claude Opus 5.5",
        is_active=is_active,
        created_at=datetime(2026, 12, 1),
        updated_at=datetime(2026, 12, 1),
    )
    return row(**{**defaults, **kwargs})


def _execute_returning(*, all=None, one_or_none=None):
    """Session whose execute() result returns the given rows from .all() / .one_or_none()."""
    result = MagicMock()
    result.all.return_value = all or []
    result.one_or_none.return_value = one_or_none
    session = make_session()
    session.execute = AsyncMock(return_value=result)
    return session


class TestGetProviderModels:
    async def test_returns_records_with_provider_name(self):
        m = _model_row()
        session = _execute_returning(all=[(m, "Anthropic")])

        [result] = await select_provider_models(session=session)

        assert isinstance(result, ProviderModelRecord)
        assert result.id == m.id
        assert result.provider_name == "Anthropic"
        assert result.model_id == "claude-opus-5-5"
        assert result.name == "Claude Opus 5.5"
        assert result.is_active is True

    async def test_no_filters_by_default(self):
        session = _execute_returning()

        assert await select_provider_models(session=session) == []
        assert params(session.execute.await_args) == []

    async def test_applies_filters(self):
        session = _execute_returning()

        await select_provider_models(
            session=session,
            provider_id=PROVIDER_ID,
            expertise="vector_embedding",
            active_only=True,
        )

        sql = str(session.execute.await_args.args[0])
        assert "provider_models.is_active" in sql
        assert params(session.execute.await_args) == [PROVIDER_ID, "vector_embedding"]


class TestGetActiveModelsForProvider:
    async def test_groups_models_by_expertise_with_names(self):
        session = _execute_returning(
            all=[
                ("chat_completion", "glm-5.3", "GLM-5.3"),
                ("vector_embedding", "bge-m3", "BGE M3"),
                ("chat_completion", "glm-5.3-flash", "GLM-5.3 Flash"),
            ]
        )

        result = await select_active_models_for_provider(
            session=session, provider_name="Melious"
        )

        assert result == {
            "chat_completion": {"glm-5.3": "GLM-5.3", "glm-5.3-flash": "GLM-5.3 Flash"},
            "vector_embedding": {"bge-m3": "BGE M3"},
        }

    async def test_filters_on_provider_name_and_active(self):
        session = _execute_returning()

        assert (
            await select_active_models_for_provider(
                session=session, provider_name="Melious"
            )
            == {}
        )
        sql = str(session.execute.await_args.args[0])
        assert "provider_models.is_active" in sql
        assert params(session.execute.await_args) == ["Melious"]


class TestInsertProviderModel:
    KWARGS = dict(
        provider_id=PROVIDER_ID,
        expertise="chat_completion",
        model_id="claude-opus-5-5",
        name="Claude Opus 5.5",
    )

    async def test_inserts_model(self):
        session = make_session(scalar=["Anthropic"])

        result = await insert_provider_model(session=session, **self.KWARGS)

        [added] = session.added
        assert isinstance(added, ProviderModelSchema)
        assert added.provider_id == PROVIDER_ID
        assert added.model_id == "claude-opus-5-5"
        assert added.name == "Claude Opus 5.5"
        assert added.is_active is True
        session.refresh.assert_not_awaited()
        session.execute.assert_not_awaited()
        assert result.provider_name == "Anthropic"
        assert result.model_id == "claude-opus-5-5"

    async def test_can_insert_disabled(self):
        session = make_session(scalar=["Anthropic"])

        result = await insert_provider_model(
            session=session, is_active=False, **self.KWARGS
        )

        assert session.added[0].is_active is False
        assert result.is_active is False

    async def test_generates_id_when_not_given(self):
        session = make_session(scalar=["Anthropic"])

        await insert_provider_model(session=session, **self.KWARGS)

        assert isinstance(session.added[0].id, uuid.UUID)

    async def test_inserts_with_given_id(self):
        model_uuid = uuid.uuid4()
        session = make_session(scalar=["Anthropic"])

        result = await insert_provider_model(
            session=session, id=model_uuid, **self.KWARGS
        )

        assert session.added[0].id == model_uuid
        assert result.id == model_uuid

    async def test_raises_when_provider_missing(self):
        session = make_session(scalar=[None])

        with pytest.raises(ProviderNotFoundError, match=str(PROVIDER_ID)):
            await insert_provider_model(session=session, **self.KWARGS)

        assert session.added == []

    @pytest.mark.parametrize(
        "constraint", ["provider_models_pkey", "uq_provider_models_provider_model"]
    )
    async def test_raises_conflict_on_any_unique_violation(self, constraint):
        model_uuid = uuid.uuid4()
        session = make_session(scalar=["Anthropic"])
        session.flush.side_effect = integrity_error(constraint=constraint)

        with pytest.raises(ProviderModelConflictError, match="claude-opus-5-5") as exc:
            await insert_provider_model(session=session, id=model_uuid, **self.KWARGS)

        assert exc.value.id == model_uuid
        assert exc.value.provider_name == "Anthropic"
        assert str(model_uuid) in str(exc.value)

    async def test_reraises_other_integrity_errors(self):
        session = make_session(scalar=["Anthropic"])
        session.flush.side_effect = integrity_error(sqlstate=FOREIGN_KEY_VIOLATION)

        with pytest.raises(IntegrityError):
            await insert_provider_model(session=session, **self.KWARGS)

    async def test_records_creating_user(self):
        user_id = uuid.uuid4()
        session = make_session(scalar=["Anthropic"])

        await insert_provider_model(session=session, created_by=user_id, **self.KWARGS)

        [added] = session.added
        assert added.created_by == user_id
        assert added.updated_by == user_id

    async def test_leaves_audit_fields_to_database_without_user(self):
        session = make_session(scalar=["Anthropic"])

        await insert_provider_model(session=session, **self.KWARGS)

        [added] = session.added
        assert added.created_by is None
        assert added.updated_by is None


class TestUpdateProviderModel:
    async def test_returns_updated_record_from_a_single_update(self):
        m = _model_row(is_active=False)
        session = _execute_returning(one_or_none=(m, "Anthropic"))

        result = await update_provider_model(session=session, id=m.id, is_active=False)

        assert result.id == m.id
        assert result.is_active is False
        assert result.provider_name == "Anthropic"
        assert result.updated_at == m.updated_at
        _audit, update = session.execute.await_args_list
        sql = str(update.args[0].compile(dialect=postgresql.dialect()))
        assert sql.startswith("UPDATE provider_models SET is_active=")
        assert "FROM provider_records" in sql
        assert "RETURNING" in sql
        session.refresh.assert_not_awaited()

    async def test_updates_only_given_fields(self):
        m = _model_row()
        session = _execute_returning(one_or_none=(m, "Anthropic"))

        await update_provider_model(
            session=session, id=m.id, name="Opus 5.5", expertise="system_one"
        )

        bound = session.execute.await_args.args[0].compile().params
        assert bound["name"] == "Opus 5.5"
        assert bound["expertise"] == "system_one"
        assert "is_active" not in bound

    async def test_only_reads_when_no_fields_given(self):
        m = _model_row()
        session = _execute_returning(one_or_none=(m, "Anthropic"))

        result = await update_provider_model(session=session, id=m.id)

        assert result.id == m.id
        session.execute.assert_awaited_once()
        assert str(session.execute.await_args.args[0]).startswith("SELECT")

    @pytest.mark.parametrize("with_admin", [True, False])
    async def test_sets_audit_admin_before_the_update(self, with_admin):
        admin_id = uuid.uuid4() if with_admin else None
        m = _model_row()
        session = _execute_returning(one_or_none=(m, "Anthropic"))

        await update_provider_model(
            session=session, id=m.id, is_active=False, updated_by=admin_id
        )

        # The audit trigger copies this setting into updated_by.
        assert params(session.execute.await_args_list[0]) == [
            "app.admin_id",
            str(admin_id) if admin_id else "",
            True,
        ]

    @pytest.mark.parametrize("fields", [{"name": "x"}, {}])
    async def test_raises_when_not_found(self, fields):
        session = _execute_returning(one_or_none=None)
        model_uuid = uuid.uuid4()

        with pytest.raises(ProviderModelNotFoundError, match=str(model_uuid)):
            await update_provider_model(session=session, id=model_uuid, **fields)


class TestDeleteProviderModel:
    async def test_deletes_and_returns_record(self):
        m = _model_row()
        session = _execute_returning(one_or_none=(m, "Anthropic"))

        result = await delete_provider_model(session=session, id=m.id)

        session.delete.assert_awaited_once_with(m)
        assert result.id == m.id
        assert result.provider_name == "Anthropic"

    async def test_raises_when_not_found(self):
        session = _execute_returning(one_or_none=None)

        with pytest.raises(ProviderModelNotFoundError):
            await delete_provider_model(session=session, id=uuid.uuid4())

        session.delete.assert_not_awaited()

    @pytest.mark.parametrize("sqlstate", [FOREIGN_KEY_VIOLATION, RESTRICT_VIOLATION])
    async def test_raises_in_use_when_model_has_usage(self, sqlstate):
        m = _model_row()
        session = _execute_returning(one_or_none=(m, "Anthropic"))
        session.flush.side_effect = integrity_error(sqlstate=sqlstate)

        with pytest.raises(ProviderModelInUseError, match="disable it instead") as exc:
            await delete_provider_model(session=session, id=m.id)

        assert exc.value.id == m.id
        assert exc.value.model_id == m.model_id

    async def test_reraises_other_integrity_errors(self):
        session = _execute_returning(one_or_none=(_model_row(), "Anthropic"))
        session.flush.side_effect = integrity_error(sqlstate=CHECK_VIOLATION)

        with pytest.raises(IntegrityError):
            await delete_provider_model(session=session, id=uuid.uuid4())


class TestSelectProviderModelUuidByModelId:
    async def test_returns_model_uuid(self):
        model_uuid = uuid.uuid4()
        session = make_session(execute=[(PROVIDER_ID, model_uuid)])

        result = await select_provider_model_uuid_by_model_id(
            session=session, provider_name="Anthropic", model_id="claude-opus-5-5"
        )

        assert result == model_uuid

    async def test_filters_on_provider_and_model_id(self):
        session = make_session(execute=[(PROVIDER_ID, uuid.uuid4())])

        await select_provider_model_uuid_by_model_id(
            session=session, provider_name="Anthropic", model_id="claude-opus-5-5"
        )

        session.execute.assert_awaited_once()
        assert params(session.execute.await_args) == ["claude-opus-5-5", "Anthropic"]

    async def test_raises_when_provider_missing(self):
        session = make_session(execute=[None])

        with pytest.raises(ProviderNotFoundError, match="Anthropic"):
            await select_provider_model_uuid_by_model_id(
                session=session, provider_name="Anthropic", model_id="claude-opus-5-5"
            )

        session.execute.assert_awaited_once()

    async def test_raises_when_model_missing(self):
        session = make_session(execute=[(PROVIDER_ID, None)])

        with pytest.raises(ProviderModelNotFoundError, match="claude-opus-5-5"):
            await select_provider_model_uuid_by_model_id(
                session=session, provider_name="Anthropic", model_id="claude-opus-5-5"
            )
