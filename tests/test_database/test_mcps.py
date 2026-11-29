import uuid

import pytest
from db_helpers import make_session, params, row

from database.mcps import (
    MCP,
    MCPNameConflictError,
    MCPNotFoundError,
    MCPRecord,
    delete_mcp_by_id,
    get_mcp_by_id,
    get_mcps,
    insert_mcp_record,
)

pytestmark = pytest.mark.asyncio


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
