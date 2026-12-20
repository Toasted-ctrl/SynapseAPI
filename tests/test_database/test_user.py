import uuid

import pytest
from db_helpers import make_session, params, row
from sqlalchemy.exc import IntegrityError

from core.config import config
from database.client import ClientType
from database.schemas.user_person import UserSchema
from database.user import (
    USERS_CLIENT_LOGIN_UQ,
    USERS_PERSON_CLIENT_UQ,
    ExternalLoginUser,
    UserClientDetails,
    UserExternalLoginConflictError,
    UserIdentity,
    UserLoginIdentity,
    UserNotFoundError,
    UserPersonClientConflictError,
    insert_user,
    select_user_by_external_login,
    select_user_login_identity_by_person_and_client,
    select_user_person_record_by_user_id,
    select_users_by_email,
)
from security.hmac import hash_hmac

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("fake_crypto")]

EMAIL = "jane@example.com"


def integrity_error(sqlstate: str, constraint: str | None) -> IntegrityError:
    """IntegrityError as raised by the asyncpg driver, carrying a Postgres
    SQLSTATE and the violated constraint name."""
    orig = Exception("integrity violation")
    orig.sqlstate = sqlstate
    orig.constraint_name = constraint
    return IntegrityError("INSERT ...", {}, orig)


class TestSelectUserPersonRecordByUserId:
    async def test_returns_user_person_record(self):
        user_id, person_id, client_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        session = make_session(
            execute=[row(id=user_id, person_id=person_id, client_id=client_id)]
        )

        result = await select_user_person_record_by_user_id(
            session=session, user_id=user_id
        )

        assert result == UserIdentity(
            user_id=user_id, person_id=person_id, client_id=client_id
        )

    async def test_raises_when_not_found(self):
        user_id = uuid.uuid4()
        session = make_session(execute=[None])

        with pytest.raises(UserNotFoundError, match=str(user_id)):
            await select_user_person_record_by_user_id(session=session, user_id=user_id)

    async def test_filters_on_user_id(self):
        user_id = uuid.uuid4()
        session = make_session(
            execute=[row(id=user_id, person_id=uuid.uuid4(), client_id=uuid.uuid4())]
        )

        await select_user_person_record_by_user_id(session=session, user_id=user_id)

        assert params(session.execute.await_args) == [user_id]


class TestSelectUsersByEmail:
    async def test_returns_users_with_their_clients(self):
        user_id, person_id, client_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        session = make_session(
            execute=[
                [
                    row(
                        user_id=user_id,
                        person_id=person_id,
                        client_id=client_id,
                        client_type="user_cli",
                        encrypted_client_name="enc:Jane CLI",
                    )
                ]
            ]
        )

        result = await select_users_by_email(session=session, email=EMAIL)

        assert result == [
            UserClientDetails(
                user_id=user_id,
                person_id=person_id,
                client_id=client_id,
                client_type=ClientType.USER_CLI,
                client_name="Jane CLI",
            )
        ]

    async def test_returns_empty_list_when_no_match(self):
        session = make_session(execute=[[]])

        assert await select_users_by_email(session=session, email=EMAIL) == []

    async def test_filters_on_blind_index_email(self):
        session = make_session(execute=[[]])

        await select_users_by_email(session=session, email=EMAIL)

        expected = hash_hmac(content=EMAIL, key=config.BLIND_INDEX_HMAC_KEY)
        assert expected in params(session.execute.await_args)
        assert EMAIL not in params(session.execute.await_args)


class TestSelectUserByExternalLogin:
    async def test_returns_user_with_person_blind_index_email(self):
        user_id, person_id, client_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        session = make_session(
            execute=[row(id=user_id, person_id=person_id, blind_index_email="bi:jane")]
        )

        result = await select_user_by_external_login(
            session=session,
            client_id=client_id,
            login_provider="Google",
            external_id="google-sub",
        )

        assert result == ExternalLoginUser(
            user_id=user_id,
            person_id=person_id,
            client_id=client_id,
            blind_index_email="bi:jane",
        )

    async def test_returns_none_when_login_not_seen(self):
        session = make_session(execute=[None])

        result = await select_user_by_external_login(
            session=session,
            client_id=uuid.uuid4(),
            login_provider="Google",
            external_id="google-sub",
        )

        assert result is None

    async def test_filters_on_client_and_external_login(self):
        client_id = uuid.uuid4()
        session = make_session(execute=[None])

        await select_user_by_external_login(
            session=session,
            client_id=client_id,
            login_provider="Google",
            external_id="google-sub",
        )

        assert params(session.execute.await_args) == [
            client_id,
            "Google",
            "google-sub",
        ]


class TestSelectUserLoginIdentityByPersonAndClient:
    async def test_returns_user_login_identity(self):
        user_id, person_id, client_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        session = make_session(
            execute=[row(id=user_id, login_provider="Google", external_id="google-sub")]
        )

        result = await select_user_login_identity_by_person_and_client(
            session=session, person_id=person_id, client_id=client_id
        )

        assert result == UserLoginIdentity(
            user_id=user_id,
            person_id=person_id,
            client_id=client_id,
            login_provider="Google",
            external_id="google-sub",
        )

    async def test_returns_null_login_for_non_external_users(self):
        user_id = uuid.uuid4()
        session = make_session(
            execute=[row(id=user_id, login_provider=None, external_id=None)]
        )

        result = await select_user_login_identity_by_person_and_client(
            session=session, person_id=uuid.uuid4(), client_id=uuid.uuid4()
        )

        assert result.login_provider is None
        assert result.external_id is None

    async def test_returns_none_when_not_found(self):
        session = make_session(execute=[None])

        result = await select_user_login_identity_by_person_and_client(
            session=session, person_id=uuid.uuid4(), client_id=uuid.uuid4()
        )

        assert result is None

    async def test_filters_on_person_and_client(self):
        person_id, client_id = uuid.uuid4(), uuid.uuid4()
        session = make_session(execute=[None])

        await select_user_login_identity_by_person_and_client(
            session=session, person_id=person_id, client_id=client_id
        )

        assert params(session.execute.await_args) == [person_id, client_id]


class TestInsertUser:
    async def test_inserts_user(self):
        person_id, client_id = uuid.uuid4(), uuid.uuid4()
        session = make_session()

        result = await insert_user(
            session=session,
            person_id=person_id,
            client_id=client_id,
            client_type=ClientType.WEB_APP,
            login_provider="Google",
            external_id="google-sub",
        )

        [added] = session.added
        assert isinstance(added, UserSchema)
        assert added.person_id == person_id
        assert added.client_id == client_id
        assert added.login_provider == "Google"
        assert added.external_id == "google-sub"
        session.flush.assert_awaited_once()
        assert result == UserIdentity(
            user_id=added.id, person_id=person_id, client_id=client_id
        )

    async def test_non_web_app_does_not_require_external_id(self):
        session = make_session()

        await insert_user(
            session=session,
            person_id=uuid.uuid4(),
            client_id=uuid.uuid4(),
            client_type=ClientType.USER_CLI,
        )

        [added] = session.added
        assert added.external_id is None
        assert added.login_provider is None

    async def test_web_app_requires_external_id(self):
        session = make_session()

        with pytest.raises(ValueError, match="external_id must not be None"):
            await insert_user(
                session=session,
                person_id=uuid.uuid4(),
                client_id=uuid.uuid4(),
                client_type=ClientType.WEB_APP,
            )

        session.add.assert_not_called()
        session.flush.assert_not_awaited()

    async def test_raises_conflict_on_duplicate_person_client(self):
        person_id, client_id = uuid.uuid4(), uuid.uuid4()
        session = make_session()
        session.flush.side_effect = integrity_error("23505", USERS_PERSON_CLIENT_UQ)

        with pytest.raises(UserPersonClientConflictError) as exc_info:
            await insert_user(
                session=session,
                person_id=person_id,
                client_id=client_id,
                client_type=ClientType.USER_CLI,
            )

        assert exc_info.value.person_id == person_id
        assert exc_info.value.client_id == client_id
        assert isinstance(exc_info.value.__cause__, IntegrityError)

    async def test_raises_conflict_on_duplicate_external_login(self):
        client_id = uuid.uuid4()
        session = make_session()
        session.flush.side_effect = integrity_error("23505", USERS_CLIENT_LOGIN_UQ)

        with pytest.raises(UserExternalLoginConflictError) as exc_info:
            await insert_user(
                session=session,
                person_id=uuid.uuid4(),
                client_id=client_id,
                client_type=ClientType.WEB_APP,
                login_provider="Google",
                external_id="google-sub",
            )

        assert exc_info.value.client_id == client_id
        assert exc_info.value.login_provider == "Google"
        assert isinstance(exc_info.value.__cause__, IntegrityError)

    async def test_reraises_other_unique_violations(self):
        session = make_session()
        session.flush.side_effect = integrity_error("23505", "some_other_uq")

        with pytest.raises(IntegrityError):
            await insert_user(
                session=session,
                person_id=uuid.uuid4(),
                client_id=uuid.uuid4(),
                client_type=ClientType.USER_CLI,
            )

    async def test_reraises_foreign_key_violation(self):
        session = make_session()
        session.flush.side_effect = integrity_error("23503", "users_person_id_fkey")

        with pytest.raises(IntegrityError):
            await insert_user(
                session=session,
                person_id=uuid.uuid4(),
                client_id=uuid.uuid4(),
                client_type=ClientType.USER_CLI,
            )
