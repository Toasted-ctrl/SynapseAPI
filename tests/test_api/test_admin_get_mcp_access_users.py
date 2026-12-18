import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.admin.tools import v1_get_mcp_access_users as endpoint
from api.v1.admin.tools.models import MCPAccessUserListRead
from database.mcp_servers import MCPNotFoundError, MCPServerRecord


@pytest.fixture
def session():
    return MagicMock(spec=AsyncSession)


@pytest.fixture
def mcp_exists(monkeypatch):
    mock = AsyncMock(
        return_value=MCPServerRecord(
            id=uuid.uuid4(),
            name="search",
            url="http://mcp",
            transport="streamable_http",
        )
    )
    monkeypatch.setattr(endpoint, "select_mcp_record_by_mcp_id", mock)
    return mock


@pytest.fixture
def select_users(monkeypatch):
    mock = AsyncMock(return_value=[])
    monkeypatch.setattr(endpoint, "select_mcp_users_access_by_mcp_id", mock)
    return mock


@pytest.mark.asyncio
class TestAdminGetMcpAccessUsers:
    async def test_returns_user_ids_with_access(
        self, session, mcp_exists, select_users
    ):
        mcp_id = uuid.uuid4()
        user_ids = [uuid.uuid4(), uuid.uuid4()]
        select_users.return_value = user_ids

        result = await endpoint.admin_get_mcp_access_users(
            mcp_id=mcp_id, session=session
        )

        assert result == MCPAccessUserListRead(user_ids=user_ids)
        select_users.assert_awaited_once_with(mcp_id=mcp_id, session=session)

    async def test_returns_empty_list_when_no_users_have_access(
        self, session, mcp_exists, select_users
    ):
        result = await endpoint.admin_get_mcp_access_users(
            mcp_id=uuid.uuid4(), session=session
        )

        assert result == MCPAccessUserListRead(user_ids=[])

    async def test_unknown_mcp_is_404(self, session, mcp_exists, select_users):
        mcp_id = uuid.uuid4()
        mcp_exists.side_effect = MCPNotFoundError(
            f"MCP with ID {mcp_id} does not exist."
        )

        with pytest.raises(HTTPException) as exc:
            await endpoint.admin_get_mcp_access_users(mcp_id=mcp_id, session=session)

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        assert str(mcp_id) in exc.value.detail
        select_users.assert_not_awaited()
