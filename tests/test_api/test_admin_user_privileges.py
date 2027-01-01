import uuid
from contextlib import asynccontextmanager
from decimal import Decimal
from unittest.mock import AsyncMock, call

import pytest
from fastapi import HTTPException, status
from pydantic import ValidationError

from api.v1.admin.users.privileges import (
    _user_privileges,
    v1_read_user_privileges,
    v1_update_user_privileges,
)
from api.v1.admin.users.privileges.models import (
    TranscriptionAccessRead,
    TranscriptionAccessUpdate,
    UserPrivilegesRead,
    UserPrivilegesUpdate,
    UserSpendLimitRead,
    UserSpendLimitUpdate,
)
from database.administrators import UserAdminRecord
from database.transcription import (
    TranscriptionAccessConflictError,
    TranscriptionAccessNotFoundError,
)
from database.user import UserNotFoundError
from database.user_usage import (
    UserSpendLimit,
    UserSpendLimitConflictError,
    UserSpendLimitNotFoundError,
)

pytestmark = pytest.mark.asyncio

USER_ID = uuid.uuid4()
ADMIN = UserAdminRecord(id=uuid.uuid4(), is_super_admin=False)
PRIVILEGES = UserPrivilegesRead(
    user_id=USER_ID,
    transcription=TranscriptionAccessRead(has_access=True),
    spend_limit=UserSpendLimitRead(spend_limit_usd=Decimal("10"), has_limit=True),
)


class _Session:
    """Stands in for AsyncSession; counts the savepoints that were opened."""

    def __init__(self):
        self.savepoints = 0

    @asynccontextmanager
    async def begin_nested(self):
        self.savepoints += 1
        yield


@pytest.fixture
def db(monkeypatch):
    """Mocks every database function the PATCH endpoint calls."""
    mocks = {
        "update_transcription_access_by_user_id": AsyncMock(),
        "insert_transcription_access_by_user_id": AsyncMock(),
        "update_user_spend_limit_by_user_id": AsyncMock(),
        "insert_user_spend_limit_by_user_id": AsyncMock(),
        "select_user_spend_limit_by_user_id": AsyncMock(
            return_value=UserSpendLimit(
                user_id=USER_ID, has_limit=True, spend_limit_usd=Decimal("0")
            )
        ),
    }
    for name, mock in mocks.items():
        monkeypatch.setattr(v1_update_user_privileges, name, mock)
    return mocks


async def _patch(payload: UserPrivilegesUpdate, session=None) -> None:
    await v1_update_user_privileges.admin_update_user_privileges(
        user_id=USER_ID, payload=payload, session=session or _Session(), admin=ADMIN
    )


@pytest.fixture(autouse=True)
def load_privileges(monkeypatch):
    """Stubs the user check, and returns the mock that loads the privileges."""
    monkeypatch.setattr(v1_update_user_privileges, "ensure_user_found", AsyncMock())
    load = AsyncMock(return_value=PRIVILEGES)
    monkeypatch.setattr(v1_update_user_privileges, "load_user_privileges", load)
    return load


class TestTranscription:
    async def test_updates_existing_record(self, db):
        await _patch(
            UserPrivilegesUpdate(
                transcription=TranscriptionAccessUpdate(has_access=False)
            )
        )

        db["update_transcription_access_by_user_id"].assert_awaited_once()
        assert (
            db["update_transcription_access_by_user_id"].await_args.kwargs["has_access"]
            is False
        )
        db["insert_transcription_access_by_user_id"].assert_not_awaited()

    async def test_grant_creates_missing_record_in_savepoint(self, db):
        db[
            "update_transcription_access_by_user_id"
        ].side_effect = TranscriptionAccessNotFoundError(user_id=USER_ID)
        session = _Session()

        await _patch(
            UserPrivilegesUpdate(
                transcription=TranscriptionAccessUpdate(has_access=True)
            ),
            session=session,
        )

        db["insert_transcription_access_by_user_id"].assert_awaited_once_with(
            session=session, user_id=USER_ID, created_by=ADMIN.id
        )
        assert session.savepoints == 1

    async def test_revoke_without_record_creates_nothing(self, db):
        db[
            "update_transcription_access_by_user_id"
        ].side_effect = TranscriptionAccessNotFoundError(user_id=USER_ID)

        await _patch(
            UserPrivilegesUpdate(
                transcription=TranscriptionAccessUpdate(has_access=False)
            )
        )

        db["insert_transcription_access_by_user_id"].assert_not_awaited()

    async def test_updates_record_created_by_concurrent_request(self, db):
        db["update_transcription_access_by_user_id"].side_effect = [
            TranscriptionAccessNotFoundError(user_id=USER_ID),
            None,
        ]
        db[
            "insert_transcription_access_by_user_id"
        ].side_effect = TranscriptionAccessConflictError(user_id=USER_ID)

        await _patch(
            UserPrivilegesUpdate(
                transcription=TranscriptionAccessUpdate(has_access=True)
            )
        )

        assert db["update_transcription_access_by_user_id"].await_count == 2


class TestSpendLimit:
    async def test_updates_only_the_given_fields(self, db):
        session = _Session()

        await _patch(
            UserPrivilegesUpdate(
                spend_limit=UserSpendLimitUpdate(spend_limit_usd=Decimal("25"))
            ),
            session=session,
        )

        db["update_user_spend_limit_by_user_id"].assert_awaited_once_with(
            session=session,
            user_id=USER_ID,
            spend_limit_usd=Decimal("25"),
            has_limit=None,
            updated_by=ADMIN.id,
        )
        db["insert_user_spend_limit_by_user_id"].assert_not_awaited()

    async def test_empty_change_touches_nothing(self, db):
        await _patch(UserPrivilegesUpdate(spend_limit=UserSpendLimitUpdate()))

        db["update_user_spend_limit_by_user_id"].assert_not_awaited()
        db["insert_user_spend_limit_by_user_id"].assert_not_awaited()

    async def test_creates_missing_limit_from_default(self, db):
        db[
            "update_user_spend_limit_by_user_id"
        ].side_effect = UserSpendLimitNotFoundError(user_id=USER_ID)
        session = _Session()

        await _patch(
            UserPrivilegesUpdate(spend_limit=UserSpendLimitUpdate(has_limit=False)),
            session=session,
        )

        db["insert_user_spend_limit_by_user_id"].assert_awaited_once_with(
            session=session,
            user_id=USER_ID,
            spend_limit_usd=Decimal("0"),
            has_limit=False,
            created_by=ADMIN.id,
        )
        assert session.savepoints == 1

    async def test_updates_limit_created_by_concurrent_request(self, db):
        db["update_user_spend_limit_by_user_id"].side_effect = [
            UserSpendLimitNotFoundError(user_id=USER_ID),
            None,
        ]
        db[
            "insert_user_spend_limit_by_user_id"
        ].side_effect = UserSpendLimitConflictError(user_id=USER_ID)

        await _patch(
            UserPrivilegesUpdate(
                spend_limit=UserSpendLimitUpdate(spend_limit_usd=Decimal("5"))
            )
        )

        assert db["update_user_spend_limit_by_user_id"].await_count == 2


class TestUpdateEndpoint:
    async def test_changes_only_the_privileges_sent(self, db):
        await _patch(
            UserPrivilegesUpdate(
                transcription=TranscriptionAccessUpdate(has_access=True)
            )
        )

        db["update_transcription_access_by_user_id"].assert_awaited_once()
        db["update_user_spend_limit_by_user_id"].assert_not_awaited()
        db["insert_user_spend_limit_by_user_id"].assert_not_awaited()

    async def test_returns_privileges_after_the_change(self, db, load_privileges):
        session = _Session()

        result = await v1_update_user_privileges.admin_update_user_privileges(
            user_id=USER_ID,
            payload=UserPrivilegesUpdate(),
            session=session,
            admin=ADMIN,
        )

        assert result == PRIVILEGES
        load_privileges.assert_awaited_once_with(session=session, user_id=USER_ID)

    async def test_unknown_user_changes_nothing(self, db, monkeypatch):
        monkeypatch.setattr(
            v1_update_user_privileges,
            "ensure_user_found",
            AsyncMock(side_effect=HTTPException(status_code=404)),
        )

        with pytest.raises(HTTPException):
            await _patch(
                UserPrivilegesUpdate(
                    transcription=TranscriptionAccessUpdate(has_access=True),
                    spend_limit=UserSpendLimitUpdate(has_limit=False),
                )
            )

        for mock in db.values():
            mock.assert_not_awaited()

    async def test_rejects_negative_spend_limit(self):
        with pytest.raises(ValidationError):
            UserPrivilegesUpdate.model_validate(
                {"spend_limit": {"spend_limit_usd": "-1"}}
            )


class TestReadEndpoint:
    async def test_returns_privileges_of_existing_user(self, monkeypatch):
        ensure = AsyncMock()
        monkeypatch.setattr(v1_read_user_privileges, "ensure_user_found", ensure)
        monkeypatch.setattr(
            v1_read_user_privileges,
            "load_user_privileges",
            AsyncMock(return_value=PRIVILEGES),
        )
        session = _Session()

        result = await v1_read_user_privileges.admin_read_user_privileges(
            user_id=USER_ID, session=session
        )

        assert result == PRIVILEGES
        ensure.assert_awaited_once_with(session=session, user_id=USER_ID)


class TestHelpers:
    async def test_ensure_user_found_maps_missing_user_to_404(self, monkeypatch):
        monkeypatch.setattr(
            _user_privileges,
            "ensure_user_exists",
            AsyncMock(side_effect=UserNotFoundError(user_id=USER_ID)),
        )

        with pytest.raises(HTTPException) as exc:
            await _user_privileges.ensure_user_found(
                session=_Session(), user_id=USER_ID
            )

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        assert exc.value.detail == str(UserNotFoundError(user_id=USER_ID))

    async def test_load_user_privileges_combines_both_privileges(self, monkeypatch):
        session = _Session()
        transcription = AsyncMock(return_value=False)
        spend_limit = AsyncMock(
            return_value=UserSpendLimit(
                user_id=USER_ID, has_limit=True, spend_limit_usd=Decimal("0")
            )
        )
        monkeypatch.setattr(
            _user_privileges,
            "select_transcription_access_status_by_user_id",
            transcription,
        )
        monkeypatch.setattr(
            _user_privileges, "select_user_spend_limit_by_user_id", spend_limit
        )

        result = await _user_privileges.load_user_privileges(
            session=session, user_id=USER_ID
        )

        assert result == UserPrivilegesRead(
            user_id=USER_ID,
            transcription=TranscriptionAccessRead(has_access=False),
            spend_limit=UserSpendLimitRead(
                spend_limit_usd=Decimal("0"), has_limit=True
            ),
        )
        assert transcription.await_args == call(session=session, user_id=USER_ID)
        assert spend_limit.await_args == call(session=session, user_id=USER_ID)
