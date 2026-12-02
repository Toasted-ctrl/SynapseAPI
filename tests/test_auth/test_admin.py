import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authenticate_admin, authenticate_super_admin
from database.admin_users import NoAdminError, UserAdminSettings
from database.user import UserIdentity

pytestmark = pytest.mark.asyncio


def admin_settings(user_id: uuid.UUID, is_super_admin: bool = False):
    """Build a UserAdminSettings as returned by get_admin_user_by_user_id."""
    return UserAdminSettings(user_id=user_id, is_super_admin=is_super_admin)


@pytest.fixture
def verified_user():
    """Create a sample UserIdentity."""
    return UserIdentity(id=uuid.uuid4())


@pytest.fixture
def mock_session():
    """Create a mock AsyncSession."""
    return MagicMock(spec=AsyncSession)


@pytest.fixture
def mock_get_admin_user_by_user_id():
    """Mock the get_admin_user_by_user_id function."""
    with patch(
        "auth.admin.get_admin_user_by_user_id",
        new=AsyncMock(),
    ) as mock:
        yield mock


class TestAuthenticateAdmin:
    """Tests for the authenticate_admin dependency function."""

    async def test_returns_user_on_success(
        self, verified_user, mock_session, mock_get_admin_user_by_user_id
    ):
        """Test that the UserIdentity is returned when the user is an admin."""
        mock_get_admin_user_by_user_id.return_value = admin_settings(verified_user.id)

        result = await authenticate_admin(user=verified_user, session=mock_session)

        assert result is verified_user
        mock_get_admin_user_by_user_id.assert_awaited_once_with(
            user_id=verified_user.id, session=mock_session
        )

    async def test_accepts_non_super_admin(
        self, verified_user, mock_session, mock_get_admin_user_by_user_id
    ):
        """Test that a basic admin (is_super_admin=False) passes verification."""
        mock_get_admin_user_by_user_id.return_value = admin_settings(
            verified_user.id, is_super_admin=False
        )

        result = await authenticate_admin(user=verified_user, session=mock_session)

        assert result is verified_user

    async def test_raises_403_when_user_is_not_admin(
        self, verified_user, mock_session, mock_get_admin_user_by_user_id
    ):
        """Test that HTTPException 403 is raised when the user is not an admin."""
        error_message = f"User {verified_user.id} is not an Admin."
        mock_get_admin_user_by_user_id.side_effect = NoAdminError(error_message)

        with pytest.raises(HTTPException) as exc_info:
            await authenticate_admin(user=verified_user, session=mock_session)

        assert exc_info.value.status_code == status.HTTP_403_FORBIDDEN
        assert str(exc_info.value.detail) == error_message
        mock_get_admin_user_by_user_id.assert_awaited_once_with(
            user_id=verified_user.id, session=mock_session
        )


class TestAuthenticateSuperAdmin:
    """Tests for the authenticate_super_admin dependency function."""

    async def test_returns_user_for_super_admin(
        self, verified_user, mock_session, mock_get_admin_user_by_user_id
    ):
        """Test that the UserIdentity is returned for a super admin."""
        mock_get_admin_user_by_user_id.return_value = admin_settings(
            verified_user.id, is_super_admin=True
        )

        result = await authenticate_super_admin(
            user=verified_user, session=mock_session
        )

        assert result is verified_user
        mock_get_admin_user_by_user_id.assert_awaited_once_with(
            user_id=verified_user.id, session=mock_session
        )

    async def test_raises_403_for_basic_admin(
        self, verified_user, mock_session, mock_get_admin_user_by_user_id
    ):
        """Test that HTTPException 403 is raised for a basic (non-super) admin."""
        mock_get_admin_user_by_user_id.return_value = admin_settings(
            verified_user.id, is_super_admin=False
        )

        with pytest.raises(HTTPException) as exc_info:
            await authenticate_super_admin(user=verified_user, session=mock_session)

        assert exc_info.value.status_code == status.HTTP_403_FORBIDDEN
        assert f"User {verified_user.id} is not a Super Admin." in str(
            exc_info.value.detail
        )

    async def test_raises_403_when_user_is_not_admin(
        self, verified_user, mock_session, mock_get_admin_user_by_user_id
    ):
        """Test that HTTPException 403 is raised when the user is not an admin at all."""
        error_message = f"User {verified_user.id} is not an Admin."
        mock_get_admin_user_by_user_id.side_effect = NoAdminError(error_message)

        with pytest.raises(HTTPException) as exc_info:
            await authenticate_super_admin(user=verified_user, session=mock_session)

        assert exc_info.value.status_code == status.HTTP_403_FORBIDDEN
        assert str(exc_info.value.detail) == error_message
        mock_get_admin_user_by_user_id.assert_awaited_once_with(
            user_id=verified_user.id, session=mock_session
        )
