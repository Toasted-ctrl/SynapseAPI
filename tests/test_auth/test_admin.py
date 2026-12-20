import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin, authorize_super_admin
from database.administrators import NoAdminError, UserAdminRecord
from database.user import UserIdentity

pytestmark = pytest.mark.asyncio


def admin_record(user_id: uuid.UUID, is_super_admin: bool = False):
    """Build a UserAdminRecord as returned by select_user_admin_record_by_user_id."""
    return UserAdminRecord(id=user_id, is_super_admin=is_super_admin)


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
def mock_select_user_admin_record_by_user_id():
    """Mock the select_user_admin_record_by_user_id function."""
    with patch(
        "auth.admin.select_user_admin_record_by_user_id",
        new=AsyncMock(),
    ) as mock:
        yield mock


class TestAuthorizeAdmin:
    """Tests for the authorize_admin dependency function."""

    async def test_returns_admin_record_on_success(
        self, verified_user, mock_session, mock_select_user_admin_record_by_user_id
    ):
        """Test that the UserAdminRecord is returned when the user is an admin."""
        record = admin_record(verified_user.user_id)
        mock_select_user_admin_record_by_user_id.return_value = record

        result = await authorize_admin(user=verified_user, session=mock_session)

        assert result is record
        mock_select_user_admin_record_by_user_id.assert_awaited_once_with(
            user_id=verified_user.user_id, session=mock_session
        )

    async def test_accepts_non_super_admin(
        self, verified_user, mock_session, mock_select_user_admin_record_by_user_id
    ):
        """Test that a basic admin (is_super_admin=False) passes verification."""
        record = admin_record(verified_user.user_id, is_super_admin=False)
        mock_select_user_admin_record_by_user_id.return_value = record

        result = await authorize_admin(user=verified_user, session=mock_session)

        assert result is record

    async def test_raises_403_when_user_is_not_admin(
        self, verified_user, mock_session, mock_select_user_admin_record_by_user_id
    ):
        """Test that HTTPException 403 is raised when the user is not an admin."""
        error_message = f"User {verified_user.user_id} is not an Administrator"
        mock_select_user_admin_record_by_user_id.side_effect = NoAdminError(
            user_id=verified_user.user_id
        )

        with pytest.raises(HTTPException) as exc_info:
            await authorize_admin(user=verified_user, session=mock_session)

        assert exc_info.value.status_code == status.HTTP_403_FORBIDDEN
        assert str(exc_info.value.detail) == error_message
        mock_select_user_admin_record_by_user_id.assert_awaited_once_with(
            user_id=verified_user.user_id, session=mock_session
        )


class TestAuthorizeSuperAdmin:
    """Tests for the authorize_super_admin dependency function."""

    async def test_returns_admin_record_for_super_admin(
        self, verified_user, mock_session, mock_select_user_admin_record_by_user_id
    ):
        """Test that the UserAdminRecord is returned for a super admin."""
        record = admin_record(verified_user.user_id, is_super_admin=True)
        mock_select_user_admin_record_by_user_id.return_value = record

        result = await authorize_super_admin(user=verified_user, session=mock_session)

        assert result is record
        mock_select_user_admin_record_by_user_id.assert_awaited_once_with(
            user_id=verified_user.user_id, session=mock_session
        )

    async def test_raises_403_for_basic_admin(
        self, verified_user, mock_session, mock_select_user_admin_record_by_user_id
    ):
        """Test that HTTPException 403 is raised for a basic (non-super) admin."""
        mock_select_user_admin_record_by_user_id.return_value = admin_record(
            verified_user.user_id, is_super_admin=False
        )

        with pytest.raises(HTTPException) as exc_info:
            await authorize_super_admin(user=verified_user, session=mock_session)

        assert exc_info.value.status_code == status.HTTP_403_FORBIDDEN
        assert f"User {verified_user.user_id} is not a Super Admin." in str(
            exc_info.value.detail
        )

    async def test_raises_403_when_user_is_not_admin(
        self, verified_user, mock_session, mock_select_user_admin_record_by_user_id
    ):
        """Test that HTTPException 403 is raised when the user is not an admin at all."""
        error_message = f"User {verified_user.user_id} is not an Administrator"
        mock_select_user_admin_record_by_user_id.side_effect = NoAdminError(
            user_id=verified_user.user_id
        )

        with pytest.raises(HTTPException) as exc_info:
            await authorize_super_admin(user=verified_user, session=mock_session)

        assert exc_info.value.status_code == status.HTTP_403_FORBIDDEN
        assert str(exc_info.value.detail) == error_message
        mock_select_user_admin_record_by_user_id.assert_awaited_once_with(
            user_id=verified_user.user_id, session=mock_session
        )
