import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.auth import v1_logout_user
from database.client import ClientIdentity, ClientType
from database.user_sessions import InvalidSessionIdError

pytestmark = pytest.mark.asyncio


def _client(client_type: ClientType = ClientType.WEB_APP) -> ClientIdentity:
    return ClientIdentity(
        id=uuid.uuid4(), client_type=client_type, encrypted_redirect_uri=None
    )


async def test_deletes_session_and_clears_cookie(monkeypatch):
    delete = AsyncMock(return_value=uuid.uuid4())
    monkeypatch.setattr(v1_logout_user, "delete_session_by_session_id", delete)
    client = _client()
    session = MagicMock(spec=AsyncSession)

    response = await v1_logout_user.logout_user(
        client=client, session_id="raw-id", session=session
    )

    delete.assert_awaited_once_with(
        session=session, session_id="raw-id", client_id=client.id
    )
    assert response.status_code == status.HTTP_204_NO_CONTENT
    cookie = response.headers["set-cookie"]
    assert cookie.startswith('session_id="";')
    assert "Max-Age=0" in cookie


async def test_rejects_missing_cookie(monkeypatch):
    delete = AsyncMock()
    monkeypatch.setattr(v1_logout_user, "delete_session_by_session_id", delete)

    with pytest.raises(HTTPException) as exc:
        await v1_logout_user.logout_user(
            client=_client(), session_id=None, session=MagicMock(spec=AsyncSession)
        )

    assert exc.value.status_code == status.HTTP_401_UNAUTHORIZED
    delete.assert_not_awaited()


@pytest.mark.parametrize(
    "client_type", [ClientType.USER_CLI, ClientType.SERVICE_ACCOUNT]
)
async def test_rejects_non_web_app_clients(monkeypatch, client_type):
    delete = AsyncMock()
    monkeypatch.setattr(v1_logout_user, "delete_session_by_session_id", delete)

    with pytest.raises(HTTPException) as exc:
        await v1_logout_user.logout_user(
            client=_client(client_type),
            session_id="raw-id",
            session=MagicMock(spec=AsyncSession),
        )

    assert exc.value.status_code == status.HTTP_401_UNAUTHORIZED
    delete.assert_not_awaited()


async def test_rejects_session_not_of_this_client(monkeypatch):
    monkeypatch.setattr(
        v1_logout_user,
        "delete_session_by_session_id",
        AsyncMock(side_effect=InvalidSessionIdError()),
    )

    with pytest.raises(HTTPException) as exc:
        await v1_logout_user.logout_user(
            client=_client(), session_id="raw-id", session=MagicMock(spec=AsyncSession)
        )

    assert exc.value.status_code == status.HTTP_401_UNAUTHORIZED
    assert exc.value.detail == str(InvalidSessionIdError())
