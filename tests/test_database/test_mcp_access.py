import uuid
from unittest.mock import AsyncMock

import pytest
from db_helpers import (
    CHECK_VIOLATION,
    UNIQUE_VIOLATION,
    integrity_error,
    make_session,
    params,
    row,
)
from sqlalchemy.exc import IntegrityError

from database.mcp_access import (
    MCP_ACCESS_PK,
    MCPAccessConflictError,
    MCPAccessNotFoundError,
    UserMCPAccessRecord,
    delete_mcp_access_by_user_id,
    insert_mcp_access_by_user_id,
    select_mcp_users_access_by_mcp_id,
)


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
