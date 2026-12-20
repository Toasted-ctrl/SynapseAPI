import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, status
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.admin.tools import v1_grant_mcp_access as endpoint
from api.v1.admin.tools.models import MCPAccessGrantCreate, MCPAccessRead
from auth.admin import UserAdminRecord
from database.administrators import NoAdminError
from database.mcp_access import (
    MCPAccessConflictError,
    UserMCPAccessRecord,
)
from database.mcp_servers import MCPNotFoundError, MCPServerRecord
from database.user import UserNotFoundError

ADMIN = UserAdminRecord(id=uuid.uuid4(), is_super_admin=False)


@pytest.fixture
def session():
    return MagicMock(spec=AsyncSession)


@pytest.fixture
def user_exists(monkeypatch):
    mock = AsyncMock(return_value=MagicMock())
    monkeypatch.setattr(endpoint, "select_user_person_record_by_user_id", mock)
    return mock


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
def insert_access(monkeypatch):
    def _record(user_id, mcp_id, **_):
        return UserMCPAccessRecord(user_id=user_id, mcp_id=mcp_id)

    mock = AsyncMock(side_effect=_record)
    monkeypatch.setattr(endpoint, "insert_mcp_access_by_user_id", mock)
    return mock


@pytest.fixture
def not_admin(monkeypatch):
    """Target user is not an Admin, so an access record must be inserted."""
    mock = AsyncMock(side_effect=NoAdminError("not an admin"))
    monkeypatch.setattr(endpoint, "select_user_admin_record_by_user_id", mock)
    return mock


@pytest.mark.asyncio
class TestAdminGrantMcpAccess:
    async def test_grants_access_and_returns_record(
        self, session, user_exists, mcp_exists, insert_access, not_admin
    ):
        user_id, mcp_id = uuid.uuid4(), uuid.uuid4()
        body = MCPAccessGrantCreate(user_id=user_id, mcp_id=mcp_id)

        result = await endpoint.admin_grant_mcp_access(
            payload=body, session=session, admin=ADMIN
        )

        assert result == MCPAccessRead(user_id=user_id, mcp_id=mcp_id)
        insert_access.assert_awaited_once_with(
            user_id=user_id,
            mcp_id=mcp_id,
            session=session,
            created_by=ADMIN.id,
        )

    async def test_checks_user_and_mcp_before_inserting(
        self, session, user_exists, mcp_exists, insert_access, not_admin
    ):
        user_id, mcp_id = uuid.uuid4(), uuid.uuid4()
        body = MCPAccessGrantCreate(user_id=user_id, mcp_id=mcp_id)

        await endpoint.admin_grant_mcp_access(
            payload=body, session=session, admin=ADMIN
        )

        user_exists.assert_awaited_once_with(session=session, user_id=user_id)
        mcp_exists.assert_awaited_once_with(session=session, mcp_id=mcp_id)

    async def test_unknown_user_is_404(
        self, session, user_exists, mcp_exists, insert_access, not_admin
    ):
        user_id = uuid.uuid4()
        user_exists.side_effect = UserNotFoundError(user_id=user_id)

        with pytest.raises(HTTPException) as exc:
            await endpoint.admin_grant_mcp_access(
                payload=MCPAccessGrantCreate(user_id=user_id, mcp_id=uuid.uuid4()),
                session=session,
                admin=ADMIN,
            )

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        assert str(user_id) in exc.value.detail
        insert_access.assert_not_awaited()

    async def test_unknown_mcp_is_404(
        self, session, user_exists, mcp_exists, insert_access, not_admin
    ):
        mcp_id = uuid.uuid4()
        mcp_exists.side_effect = MCPNotFoundError(
            f"MCP with ID {mcp_id} does not exist."
        )

        with pytest.raises(HTTPException) as exc:
            await endpoint.admin_grant_mcp_access(
                payload=MCPAccessGrantCreate(user_id=uuid.uuid4(), mcp_id=mcp_id),
                session=session,
                admin=ADMIN,
            )

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        assert str(mcp_id) in exc.value.detail
        insert_access.assert_not_awaited()

    async def test_admin_user_gets_access_without_insert(
        self, session, user_exists, mcp_exists, insert_access, monkeypatch
    ):
        user_id, mcp_id = uuid.uuid4(), uuid.uuid4()
        monkeypatch.setattr(
            endpoint,
            "select_user_admin_record_by_user_id",
            AsyncMock(return_value=UserAdminRecord(id=user_id, is_super_admin=False)),
        )

        result = await endpoint.admin_grant_mcp_access(
            payload=MCPAccessGrantCreate(user_id=user_id, mcp_id=mcp_id),
            session=session,
            admin=ADMIN,
        )

        assert result == MCPAccessRead(user_id=user_id, mcp_id=mcp_id)
        insert_access.assert_not_awaited()

    async def test_existing_access_is_409(
        self, session, user_exists, mcp_exists, insert_access, not_admin
    ):
        user_id, mcp_id = uuid.uuid4(), uuid.uuid4()
        insert_access.side_effect = MCPAccessConflictError(
            user_id=user_id, mcp_id=mcp_id
        )

        with pytest.raises(HTTPException) as exc:
            await endpoint.admin_grant_mcp_access(
                payload=MCPAccessGrantCreate(user_id=user_id, mcp_id=mcp_id),
                session=session,
                admin=ADMIN,
            )

        assert exc.value.status_code == status.HTTP_409_CONFLICT
        assert "already exists" in exc.value.detail


class TestMCPAccessGrantCreate:
    def test_accepts_user_id_and_mcp_id(self):
        user_id, mcp_id = uuid.uuid4(), uuid.uuid4()

        body = MCPAccessGrantCreate(user_id=user_id, mcp_id=mcp_id)

        assert body.user_id == user_id
        assert body.mcp_id == mcp_id

    @pytest.mark.parametrize(
        "overrides",
        [
            {"user_id": "not-a-uuid"},
            {"mcp_id": "not-a-uuid"},
        ],
    )
    def test_rejects_non_uuid_ids(self, overrides):
        data = {"user_id": uuid.uuid4(), "mcp_id": uuid.uuid4()} | overrides

        with pytest.raises(ValidationError):
            MCPAccessGrantCreate(**data)

    @pytest.mark.parametrize("missing", ["user_id", "mcp_id"])
    def test_rejects_missing_ids(self, missing):
        data = {"user_id": uuid.uuid4(), "mcp_id": uuid.uuid4()}
        del data[missing]

        with pytest.raises(ValidationError):
            MCPAccessGrantCreate(**data)
