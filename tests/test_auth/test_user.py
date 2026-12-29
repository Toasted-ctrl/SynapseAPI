import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.user import authorize_transcription_user
from database.transcription import TranscriptionUserAccessError
from database.user import UserIdentity

pytestmark = pytest.mark.asyncio


@pytest.fixture
def verified_user():
    """Create a sample UserIdentity."""
    return UserIdentity(
        user_id=uuid.uuid4(), person_id=uuid.uuid4(), client_id=uuid.uuid4()
    )


@pytest.fixture
def mock_session():
    """Create a mock AsyncSession."""
    return MagicMock(spec=AsyncSession)


@pytest.fixture
def mock_select_access():
    """Mock the select_user_transcription_access_by_user_id function."""
    with patch(
        "auth.user.select_user_transcription_access_by_user_id",
        new=AsyncMock(),
    ) as mock:
        yield mock


class TestAuthorizeTranscriptionUser:
    """Tests for the authorize_transcription_user dependency function."""

    async def test_returns_user_with_access(
        self, verified_user, mock_session, mock_select_access
    ):
        """Test that the UserIdentity is returned when the user has access."""
        mock_select_access.return_value = verified_user.user_id

        result = await authorize_transcription_user(
            user=verified_user, session=mock_session
        )

        assert result is verified_user
        mock_select_access.assert_awaited_once_with(
            session=mock_session, user_id=verified_user.user_id
        )

    async def test_raises_403_without_access(
        self, verified_user, mock_session, mock_select_access
    ):
        """Test that HTTPException 403 is raised when the user has no access."""
        mock_select_access.side_effect = TranscriptionUserAccessError(
            user_id=verified_user.user_id
        )

        with pytest.raises(HTTPException) as exc_info:
            await authorize_transcription_user(user=verified_user, session=mock_session)

        assert exc_info.value.status_code == status.HTTP_403_FORBIDDEN
        assert str(exc_info.value.detail) == (
            f"User {verified_user.user_id} is missing transcription privileges"
        )
