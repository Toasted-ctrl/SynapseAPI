import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.admin.tools import v1_revoke_mcp_access as endpoint
from database.mcp_access import MCPAccessNotFoundError, UserMCPAccessRecord


@pytest.fixture
def session():
    return MagicMock(spec=AsyncSession)


@pytest.fixture
def delete_access(monkeypatch):
    mock = AsyncMock(
        side_effect=lambda user_id, mcp_id, **_: UserMCPAccessRecord(
            user_id=user_id, mcp_id=mcp_id
        )
    )
    monkeypatch.setattr(endpoint, "delete_mcp_access_by_user_id", mock)
    return mock


@pytest.mark.asyncio
class TestAdminRevokeMcpAccess:
    async def test_revokes_access(self, session, delete_access):
        user_id, mcp_id = uuid.uuid4(), uuid.uuid4()

        result = await endpoint.admin_revoke_mcp_access(
            user_id=user_id, mcp_id=mcp_id, session=session
        )

        assert result is None
        delete_access.assert_awaited_once_with(
            user_id=user_id, mcp_id=mcp_id, session=session
        )

    async def test_missing_access_record_is_404(self, session, delete_access):
        user_id, mcp_id = uuid.uuid4(), uuid.uuid4()
        delete_access.side_effect = MCPAccessNotFoundError(
            user_id=user_id, mcp_id=mcp_id
        )

        with pytest.raises(HTTPException) as exc:
            await endpoint.admin_revoke_mcp_access(
                user_id=user_id, mcp_id=mcp_id, session=session
            )

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        assert "does not exist" in exc.value.detail
