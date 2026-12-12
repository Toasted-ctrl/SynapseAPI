import uuid
from unittest.mock import AsyncMock

import pytest
from db_helpers import make_session, params, row
from sqlalchemy.exc import IntegrityError

from database.mcps import (
    MCP,
    MCPNameConflictError,
    MCPNotFoundError,
    MCPRecord,
    delete_mcp_by_id,
    get_active_mcps_by_ids,
    get_mcp_by_id,
    get_mcps,
    insert_mcp_record,
    select_mcp_records,
    update_mcp_record,
)
from database.schemas.audit import AUDIT_ADMIN_SETTING

pytestmark = pytest.mark.asyncio


def integrity_error(sqlstate: str) -> IntegrityError:
    """IntegrityError as raised by the asyncpg driver, carrying a Postgres SQLSTATE."""
    orig = Exception("integrity violation")
    orig.sqlstate = sqlstate
    return IntegrityError("STATEMENT", {}, orig)


UNIQUE_VIOLATION = "23505"
CHECK_VIOLATION = "23514"


class TestGetMcps:
    async def test_returns_all_mcps(self):
        a, b = uuid.uuid4(), uuid.uuid4()
        session = make_session(
            scalars=[[row(id=a, name="search"), row(id=b, name="files")]]
        )

        assert await get_mcps(session=session) == [
            MCP(id=a, name="search"),
            MCP(id=b, name="files"),
        ]

    async def test_returns_empty_list_when_none(self):
        session = make_session(scalars=[[]])

        assert await get_mcps(session=session) == []

    async def test_only_selects_active_mcps(self):
        session = make_session(scalars=[[]])

        await get_mcps(session=session)

        assert "is_active" in str(session.scalars.await_args.args[0])


class TestSelectMcpRecords:
    async def test_returns_full_records_including_disabled(self):
        a = mcp_row(name="files")
        b = mcp_row(name="search", is_active=False)
        session = make_session(scalars=[[a, b]])

        assert await select_mcp_records(session=session) == [
            MCPRecord(
                id=a.id, name="files", url="http://mcp", transport="streamable_http"
            ),
            MCPRecord(
                id=b.id,
                name="search",
                url="http://mcp",
                transport="streamable_http",
                is_active=False,
            ),
        ]

    async def test_does_not_filter_on_active_and_orders_by_name(self):
        session = make_session(scalars=[[]])

        await select_mcp_records(session=session)

        stmt = str(session.scalars.await_args.args[0])
        assert "WHERE" not in stmt
        assert "ORDER BY mcp_servers.name" in stmt


class TestGetActiveMcpsByIds:
    async def test_returns_records_for_found_mcps(self):
        a = mcp_row(name="search")
        b = mcp_row(name="files", transport="sse")
        session = make_session(scalars=[[a, b]])

        result = await get_active_mcps_by_ids(session=session, mcp_ids=[a.id, b.id])

        assert result == [
            MCPRecord(
                id=a.id, name="search", url="http://mcp", transport="streamable_http"
            ),
            MCPRecord(id=b.id, name="files", url="http://mcp", transport="sse"),
        ]

    async def test_queries_given_ids_and_active_only_in_one_query(self):
        ids = [uuid.uuid4(), uuid.uuid4()]
        session = make_session(scalars=[[]])

        await get_active_mcps_by_ids(session=session, mcp_ids=ids)

        session.scalars.assert_awaited_once()
        stmt = session.scalars.await_args.args[0]
        assert "is_active" in str(stmt)
        assert params(session.scalars.await_args) == [ids]

    async def test_skips_query_for_empty_ids(self):
        session = make_session()

        assert await get_active_mcps_by_ids(session=session, mcp_ids=[]) == []
        session.scalars.assert_not_awaited()


class TestGetMcpById:
    async def test_returns_config(self):
        mcp_id = uuid.uuid4()
        session = make_session(
            execute=[
                row(
                    id=mcp_id,
                    name="search",
                    url="http://mcp",
                    transport="streamable_http",
                    is_active=True,
                )
            ]
        )

        result = await get_mcp_by_id(session=session, mcp_id=mcp_id)

        assert result == MCPRecord(
            id=mcp_id, name="search", url="http://mcp", transport="streamable_http"
        )
        assert params(session.execute.await_args) == [mcp_id]

    async def test_raises_when_not_found(self):
        session = make_session(execute=[None])

        with pytest.raises(ValueError, match="does not exist"):
            await get_mcp_by_id(session=session, mcp_id=uuid.uuid4())


class TestInsertMcp:
    async def test_returns_record_with_generated_id(self):
        session = make_session()
        record = MCPRecord(
            name="test_mcp",
            url="http://localhost:8000",
            transport="streamable_http",
        )

        result = await insert_mcp_record(session=session, mcp_config=record)

        assert isinstance(result.id, uuid.UUID)
        assert result == MCPRecord(
            id=result.id,
            name="test_mcp",
            url="http://localhost:8000",
            transport="streamable_http",
        )

    async def test_adds_mcp_with_correct_fields(self):
        session = make_session()
        record = MCPRecord(
            name="search",
            url="http://mcp-server",
            transport="sse",
        )

        await insert_mcp_record(session=session, mcp_config=record)

        assert len(session.added) == 1
        added = session.added[0]
        assert added.name == "search"
        assert added.url == "http://mcp-server"
        assert added.transport == "sse"
        assert isinstance(added.id, uuid.UUID)

    async def test_uses_provided_id(self):
        session = make_session()
        provided_id = uuid.uuid4()
        record = MCPRecord(
            id=provided_id,
            name="test",
            url="http://example.com",
            transport="http",
        )

        result = await insert_mcp_record(session=session, mcp_config=record)

        assert result.id == provided_id
        assert session.added[0].id == provided_id

    async def test_raises_on_name_conflict(self):
        session = make_session(
            execute=[
                row(
                    id=uuid.uuid4(),
                    name="duplicate",
                    url="http://existing",
                    transport="sse",
                )
            ]
        )
        record = MCPRecord(
            name="duplicate",
            url="http://new",
            transport="streamable_http",
        )

        with pytest.raises(MCPNameConflictError, match="already exists"):
            await insert_mcp_record(session=session, mcp_config=record)

    async def test_sets_created_and_updated_by_to_admin(self):
        session = make_session()
        admin_id = uuid.uuid4()
        record = MCPRecord(name="search", url="http://mcp", transport="sse")

        await insert_mcp_record(session=session, mcp_config=record, created_by=admin_id)

        added = session.added[0]
        assert added.created_by == admin_id
        assert added.updated_by == admin_id

    async def test_admin_columns_none_when_added_by_system(self):
        session = make_session()
        record = MCPRecord(name="search", url="http://mcp", transport="sse")

        await insert_mcp_record(session=session, mcp_config=record)

        added = session.added[0]
        assert added.created_by is None
        assert added.updated_by is None

    async def test_raises_name_conflict_on_concurrent_insert(self):
        session = make_session()
        session.flush = AsyncMock(side_effect=integrity_error(UNIQUE_VIOLATION))
        record = MCPRecord(name="race", url="http://mcp", transport="sse")

        with pytest.raises(MCPNameConflictError, match="already exists"):
            await insert_mcp_record(session=session, mcp_config=record)

    async def test_reraises_other_integrity_errors(self):
        session = make_session()
        session.flush = AsyncMock(side_effect=integrity_error(CHECK_VIOLATION))
        record = MCPRecord(name="bad", url="http://mcp", transport="carrier_pigeon")

        with pytest.raises(IntegrityError):
            await insert_mcp_record(session=session, mcp_config=record)


def assert_audit_admin(session, expected: str) -> None:
    """Asserts the last execute() set the audit admin setting to `expected`."""
    assert params(session.execute.await_args) == [
        AUDIT_ADMIN_SETTING,
        expected,
        True,
    ]


def mcp_row(**overrides):
    fields = dict(
        id=uuid.uuid4(),
        name="search",
        url="http://mcp",
        transport="streamable_http",
        is_active=True,
        updated_by=None,
    )
    return row(**(fields | overrides))


class TestUpdateMcp:
    # execute() calls in order: fetch the MCP, [check the new name], set_config.

    async def test_updates_given_fields_and_returns_record(self):
        existing = mcp_row()
        session = make_session(execute=[existing, None, None])

        result = await update_mcp_record(
            session=session,
            mcp_id=existing.id,
            name="files",
            url="http://new",
            transport="sse",
        )

        assert result == MCPRecord(
            id=existing.id, name="files", url="http://new", transport="sse"
        )

    async def test_leaves_omitted_fields_unchanged(self):
        existing = mcp_row()
        session = make_session(execute=[existing, None])

        result = await update_mcp_record(
            session=session, mcp_id=existing.id, url="http://new"
        )

        assert result.name == "search"
        assert result.transport == "streamable_http"
        assert result.url == "http://new"

    async def test_passes_admin_to_audit_trigger_before_flush(self):
        existing = mcp_row()
        session = make_session(execute=[existing, None])
        admin_id = uuid.uuid4()
        session.flush = AsyncMock(
            side_effect=lambda: assert_audit_admin(session, str(admin_id))
        )

        await update_mcp_record(
            session=session, mcp_id=existing.id, url="http://new", updated_by=admin_id
        )

        session.flush.assert_awaited_once()

    async def test_system_update_passes_no_admin(self):
        existing = mcp_row(updated_by=uuid.uuid4())
        session = make_session(execute=[existing, None])

        await update_mcp_record(session=session, mcp_id=existing.id, url="http://new")

        assert_audit_admin(session, "")

    async def test_disables_and_enables_mcp(self):
        existing = mcp_row()
        session = make_session(execute=[existing, None, existing, None])

        disabled = await update_mcp_record(
            session=session, mcp_id=existing.id, is_active=False
        )
        assert disabled.is_active is False
        assert existing.is_active is False

        enabled = await update_mcp_record(
            session=session, mcp_id=existing.id, is_active=True
        )
        assert enabled.is_active is True

    async def test_omitting_is_active_leaves_it_unchanged(self):
        existing = mcp_row(is_active=False)
        session = make_session(execute=[existing, None])

        result = await update_mcp_record(
            session=session, mcp_id=existing.id, url="http://new"
        )

        assert result.is_active is False

    async def test_does_not_write_updated_by_itself(self):
        previous_admin = uuid.uuid4()
        existing = mcp_row(updated_by=previous_admin)
        session = make_session(execute=[existing, None])

        await update_mcp_record(
            session=session, mcp_id=existing.id, url="http://new", updated_by=None
        )

        assert existing.updated_by == previous_admin

    async def test_raises_when_not_found(self):
        session = make_session(execute=[None])

        with pytest.raises(MCPNotFoundError, match="does not exist"):
            await update_mcp_record(session=session, mcp_id=uuid.uuid4(), name="x")

    async def test_raises_when_name_taken_by_other_mcp(self):
        existing = mcp_row()
        other = mcp_row(name="files")
        session = make_session(execute=[existing, other])

        with pytest.raises(MCPNameConflictError, match="already exists"):
            await update_mcp_record(session=session, mcp_id=existing.id, name="files")
        assert existing.name == "search"

    async def test_keeping_own_name_is_not_a_conflict(self):
        existing = mcp_row()
        session = make_session(execute=[existing, None])

        result = await update_mcp_record(
            session=session, mcp_id=existing.id, name="search", url="http://new"
        )

        assert result.name == "search"
        # Fetch + set_config only, no name lookup.
        assert session.execute.await_count == 2

    async def test_raises_name_conflict_on_concurrent_update(self):
        existing = mcp_row()
        session = make_session(execute=[existing, None, None])
        session.flush = AsyncMock(side_effect=integrity_error(UNIQUE_VIOLATION))

        with pytest.raises(MCPNameConflictError, match="already exists"):
            await update_mcp_record(session=session, mcp_id=existing.id, name="files")


class TestDeleteMcp:
    async def test_deletes_mcp(self):
        mcp_id = uuid.uuid4()
        mcp_row = row(id=mcp_id, name="test", url="http://test", transport="http")
        session = make_session(execute=[mcp_row])

        await delete_mcp_by_id(session=session, mcp_id=mcp_id)

        session.delete.assert_awaited_once_with(mcp_row)

    async def test_raises_when_not_found(self):
        session = make_session(execute=[None])

        with pytest.raises(MCPNotFoundError, match="does not exist"):
            await delete_mcp_by_id(session=session, mcp_id=uuid.uuid4())

    async def test_uses_correct_id_in_query(self):
        mcp_id = uuid.uuid4()
        mcp_row = row(id=mcp_id, name="test", url="http://test", transport="http")
        session = make_session(execute=[mcp_row])

        await delete_mcp_by_id(session=session, mcp_id=mcp_id)

        assert params(session.execute.await_args) == [mcp_id]
