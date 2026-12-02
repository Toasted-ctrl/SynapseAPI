import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.client import authenticate_client
from database.client import (
    ClientIdentity,
    ClientType,
    DeactivatedClientError,
    InvalidKeyError,
)

pytestmark = pytest.mark.asyncio


@pytest.fixture
def mock_session():
    """Create a mock AsyncSession."""
    return MagicMock(spec=AsyncSession)


@pytest.fixture
def mock_select_client_identity_from_api_key():
    """Mock the select_client_identity_from_api_key function."""
    with patch(
        "auth.client.select_client_identity_from_api_key",
        new=AsyncMock(),
    ) as mock:
        yield mock


class TestAuthenticateClient:
    """Tests for the authenticate_client dependency function."""

    async def test_returns_client_identity_on_success(
        self, mock_session, mock_select_client_identity_from_api_key
    ):
        """Test that a ClientIdentity is returned for a valid API key."""
        api_key = "valid-api-key"
        client = ClientIdentity(
            id=uuid.uuid4(),
            client_type=ClientType.USER_CLI,
            encrypted_redirect_uri=None,
        )
        mock_select_client_identity_from_api_key.return_value = client

        result = await authenticate_client(api_key=api_key, session=mock_session)

        assert result is client
        mock_select_client_identity_from_api_key.assert_awaited_once_with(
            session=mock_session, api_key=api_key
        )

    async def test_raises_401_when_api_key_missing(
        self, mock_session, mock_select_client_identity_from_api_key
    ):
        """Test that HTTPException 401 is raised when no API key is provided."""
        with pytest.raises(HTTPException) as exc_info:
            await authenticate_client(api_key="", session=mock_session)

        assert exc_info.value.status_code == status.HTTP_401_UNAUTHORIZED
        assert str(exc_info.value.detail) == "Missing API Key"
        mock_select_client_identity_from_api_key.assert_not_awaited()

    async def test_raises_401_when_api_key_invalid(
        self, mock_session, mock_select_client_identity_from_api_key
    ):
        """Test that HTTPException 401 is raised for an unknown API key."""
        api_key = "invalid-api-key"
        mock_select_client_identity_from_api_key.side_effect = InvalidKeyError(
            "Invalid API key"
        )

        with pytest.raises(HTTPException) as exc_info:
            await authenticate_client(api_key=api_key, session=mock_session)

        assert exc_info.value.status_code == status.HTTP_401_UNAUTHORIZED
        assert str(exc_info.value.detail) == "Invalid API key"
        mock_select_client_identity_from_api_key.assert_awaited_once_with(
            session=mock_session, api_key=api_key
        )

    async def test_raises_401_when_client_deactivated(
        self, mock_session, mock_select_client_identity_from_api_key
    ):
        """Test that HTTPException 401 is raised for a deactivated Client."""
        api_key = "deactivated-api-key"
        mock_select_client_identity_from_api_key.side_effect = DeactivatedClientError(
            "Deactivated Client"
        )

        with pytest.raises(HTTPException) as exc_info:
            await authenticate_client(api_key=api_key, session=mock_session)

        assert exc_info.value.status_code == status.HTTP_401_UNAUTHORIZED
        assert (
            str(exc_info.value.detail)
            == "Deactivated Client, please contact your administrator"
        )
        mock_select_client_identity_from_api_key.assert_awaited_once_with(
            session=mock_session, api_key=api_key
        )
