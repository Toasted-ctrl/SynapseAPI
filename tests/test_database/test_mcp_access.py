import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from db_helpers import make_session, params, row
from sqlalchemy.exc import IntegrityError

from database.mcp_access import (
    MCP_ACCESS_PK,
    MCPAccessConflictError,
    MCPAccessNotFoundError,
    UserMCPAccessRecord,
    _is_mcp_access_duplicate,
    delete_mcp_access_by_user_id,
    insert_mcp_access_by_user_id,
    select_mcp_users_access_by_mcp_id,
)


def integrity_error(
    sqlstate: str | None = None,
    constraint: str | None = None,
    pgcode: str | None = None,
) -> IntegrityError:
    """IntegrityError carrying a Postgres SQLSTATE and, psycopg-style,
    optionally the violated constraint's name via orig.diag. asyncpg exposes
    the constraint name as a direct attribute instead; see the asyncpg-shape
    tests below."""
    orig = Exception("integrity violation")
    if sqlstate is not None:
        orig.sqlstate = sqlstate
    if pgcode is not None:
        orig.pgcode = pgcode
    if constraint is not None:
        orig.diag = SimpleNamespace(constraint_name=constraint)
    return IntegrityError("STATEMENT", {}, orig)


UNIQUE_VIOLATION = "23505"
CHECK_VIOLATION = "23514"


class TestIsMcpAccessDuplicate:
    def test_true_for_primary_key_unique_violation(self):
        exc = integrity_error(UNIQUE_VIOLATION, constraint=MCP_ACCESS_PK)

        assert _is_mcp_access_duplicate(exc) is True

    def test_true_for_asyncpg_shape_constraint_attribute(self):
        """asyncpg exposes the constraint name directly on the error, not via diag."""
        orig = Exception("integrity violation")
        orig.sqlstate = UNIQUE_VIOLATION
        orig.constraint_name = MCP_ACCESS_PK

        assert _is_mcp_access_duplicate(IntegrityError("STATEMENT", {}, orig)) is True

    def test_false_for_asyncpg_shape_other_constraint(self):
        orig = Exception("integrity violation")
        orig.sqlstate = UNIQUE_VIOLATION
        orig.constraint_name = "some_other_key"

        assert _is_mcp_access_duplicate(IntegrityError("STATEMENT", {}, orig)) is False

    def test_true_when_pgcode_used_instead_of_sqlstate(self):
        exc = integrity_error(pgcode=UNIQUE_VIOLATION, constraint=MCP_ACCESS_PK)

        assert _is_mcp_access_duplicate(exc) is True

    def test_false_for_other_sqlstate(self):
        exc = integrity_error(CHECK_VIOLATION, constraint=MCP_ACCESS_PK)

        assert _is_mcp_access_duplicate(exc) is False

    def test_false_for_unique_violation_on_other_constraint(self):
        exc = integrity_error(UNIQUE_VIOLATION, constraint="some_other_key")

        assert _is_mcp_access_duplicate(exc) is False

    def test_false_when_no_constraint_reported(self):
        exc = integrity_error(UNIQUE_VIOLATION)

        assert _is_mcp_access_duplicate(exc) is False

    def test_false_when_no_orig(self):
        assert _is_mcp_access_duplicate(IntegrityError("STATEMENT", {}, None)) is False

    def test_false_when_no_sqlstate_or_pgcode(self):
        assert _is_mcp_access_duplicate(integrity_error()) is False


@pytest.mark.asyncio
class TestInsertMcpAccessByUserId:
    async def test_returns_record_with_granted_access(self):
        user_id, mcp_id = uuid.uuid4(), uuid.uuid4()
        session = make_session()

        result = await insert_mcp_access_by_user_id(
            user_id=user_id, mcp_id=mcp_id, session=session
        )

        assert result == UserMCPAccessRecord(user_id=user_id, mcp_id=mcp_id)

    async def test_adds_schema_with_correct_fields(self):
        user_id, mcp_id = uuid.uuid4(), uuid.uuid4()
        session = make_session()

        await insert_mcp_access_by_user_id(
            user_id=user_id, mcp_id=mcp_id, session=session
        )

        assert len(session.added) == 1
        added = session.added[0]
        assert added.user_id == user_id
        assert added.mcp_id == mcp_id

    async def test_sets_created_and_updated_by_to_admin(self):
        admin_id = uuid.uuid4()
        session = make_session()

        await insert_mcp_access_by_user_id(
            user_id=uuid.uuid4(),
            mcp_id=uuid.uuid4(),
            session=session,
            created_by=admin_id,
        )

        added = session.added[0]
        assert added.created_by == admin_id
        assert added.updated_by == admin_id

    async def test_admin_columns_none_when_created_by_none(self):
        session = make_session()

        await insert_mcp_access_by_user_id(
            user_id=uuid.uuid4(), mcp_id=uuid.uuid4(), session=session
        )

        added = session.added[0]
        assert added.created_by is None
        assert added.updated_by is None

    async def test_raises_conflict_on_duplicate_primary_key(self):
        user_id, mcp_id = uuid.uuid4(), uuid.uuid4()
        session = make_session()
        session.flush = AsyncMock(
            side_effect=integrity_error(UNIQUE_VIOLATION, constraint=MCP_ACCESS_PK)
        )

        with pytest.raises(MCPAccessConflictError, match="already exists") as exc_info:
            await insert_mcp_access_by_user_id(
                user_id=user_id, mcp_id=mcp_id, session=session
            )

        assert exc_info.value.user_id == user_id
        assert exc_info.value.mcp_id == mcp_id
        assert isinstance(exc_info.value.__cause__, IntegrityError)

    async def test_reraises_unique_violation_on_other_constraint(self):
        session = make_session()
        session.flush = AsyncMock(
            side_effect=integrity_error(UNIQUE_VIOLATION, constraint="other_key")
        )

        with pytest.raises(IntegrityError):
            await insert_mcp_access_by_user_id(
                user_id=uuid.uuid4(), mcp_id=uuid.uuid4(), session=session
            )

    async def test_reraises_non_unique_integrity_error(self):
        session = make_session()
        session.flush = AsyncMock(
            side_effect=integrity_error(CHECK_VIOLATION, constraint=MCP_ACCESS_PK)
        )

        with pytest.raises(IntegrityError):
            await insert_mcp_access_by_user_id(
                user_id=uuid.uuid4(), mcp_id=uuid.uuid4(), session=session
            )

    async def test_reraises_integrity_error_without_orig(self):
        session = make_session()
        session.flush = AsyncMock(side_effect=IntegrityError("STATEMENT", {}, None))

        with pytest.raises(IntegrityError):
            await insert_mcp_access_by_user_id(
                user_id=uuid.uuid4(), mcp_id=uuid.uuid4(), session=session
            )


@pytest.mark.asyncio
class TestSelectMcpUsersAccessByMcpId:
    async def test_returns_user_ids_with_access_record(self):
        user_ids = [uuid.uuid4(), uuid.uuid4()]
        session = make_session(execute=[user_ids])

        result = await select_mcp_users_access_by_mcp_id(
            mcp_id=uuid.uuid4(), session=session
        )

        assert result == user_ids

    async def test_returns_empty_list_when_no_access_records(self):
        session = make_session(execute=[[]])

        assert (
            await select_mcp_users_access_by_mcp_id(
                mcp_id=uuid.uuid4(), session=session
            )
            == []
        )

    async def test_filters_by_mcp_id_and_selects_user_id(self):
        mcp_id = uuid.uuid4()
        session = make_session(execute=[[]])

        await select_mcp_users_access_by_mcp_id(mcp_id=mcp_id, session=session)

        stmt = str(session.execute.await_args.args[0])
        assert "mcp_access.user_id" in stmt
        assert "mcp_access.mcp_id" in stmt
        assert params(session.execute.await_args) == [mcp_id]


@pytest.mark.asyncio
class TestDeleteMcpAccessByUserId:
    async def test_deletes_access_and_returns_record(self):
        user_id, mcp_id = uuid.uuid4(), uuid.uuid4()
        access_row = row(user_id=user_id, mcp_id=mcp_id)
        session = make_session(execute=[access_row])

        result = await delete_mcp_access_by_user_id(
            user_id=user_id, mcp_id=mcp_id, session=session
        )

        assert result == UserMCPAccessRecord(user_id=user_id, mcp_id=mcp_id)
        session.delete.assert_awaited_once_with(access_row)

    async def test_queries_by_user_id_and_mcp_id(self):
        user_id, mcp_id = uuid.uuid4(), uuid.uuid4()
        session = make_session(execute=[row(user_id=user_id, mcp_id=mcp_id)])

        await delete_mcp_access_by_user_id(
            user_id=user_id, mcp_id=mcp_id, session=session
        )

        assert params(session.execute.await_args) == [user_id, mcp_id]

    async def test_raises_when_access_record_does_not_exist(self):
        user_id, mcp_id = uuid.uuid4(), uuid.uuid4()
        session = make_session(execute=[None])

        with pytest.raises(MCPAccessNotFoundError, match="does not exist") as exc_info:
            await delete_mcp_access_by_user_id(
                user_id=user_id, mcp_id=mcp_id, session=session
            )

        assert exc_info.value.user_id == user_id
        assert exc_info.value.mcp_id == mcp_id
        session.delete.assert_not_awaited()
