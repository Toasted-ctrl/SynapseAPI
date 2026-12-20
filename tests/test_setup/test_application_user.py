import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from database.client import ClientType
from database.person import (
    PersonEmailConflictError,
    PersonEmailExistsError,
    PersonRecord,
)
from database.user import (
    ExternalLoginUser,
    UserExternalLoginConflictError,
    UserIdentity,
    UserLoginIdentity,
    UserPersonClientConflictError,
)
from setup.application_user import (
    ApplicationUserLoginMismatchError,
    VerifiedApplicationUser,
    get_or_create_application_user,
)

pytestmark = pytest.mark.asyncio

MODULE = "setup.application_user"

PERSON_ID = uuid.uuid4()
CLIENT_ID = uuid.uuid4()
USER_ID = uuid.uuid4()
PROVIDER = "Google"
SUB = "google-sub"
EMAIL = "jane@example.com"
IDENTITY = UserIdentity(user_id=USER_ID, person_id=PERSON_ID, client_id=CLIENT_ID)
VERIFIED = VerifiedApplicationUser(
    client_id=CLIENT_ID, user_id=USER_ID, person_id=PERSON_ID
)


def blind_index(email: str) -> str:
    return f"bi:{email}"


def known_user(email: str = EMAIL) -> ExternalLoginUser:
    return ExternalLoginUser(
        user_id=USER_ID,
        person_id=PERSON_ID,
        client_id=CLIENT_ID,
        blind_index_email=blind_index(email),
    )


def login_identity(
    login_provider: str | None = PROVIDER, external_id: str | None = SUB
) -> UserLoginIdentity:
    return UserLoginIdentity(
        user_id=USER_ID,
        person_id=PERSON_ID,
        client_id=CLIENT_ID,
        login_provider=login_provider,
        external_id=external_id,
    )


def make_session():
    """Mock AsyncSession whose begin_nested() works as an async context manager,
    recording whether the savepoint block exited with an exception."""
    session = MagicMock()
    savepoint = MagicMock()
    savepoint.__aenter__ = AsyncMock(return_value=savepoint)
    savepoint.__aexit__ = AsyncMock(return_value=False)
    session.begin_nested = MagicMock(return_value=savepoint)
    session.savepoint = savepoint
    return session


async def call(session):
    return await get_or_create_application_user(
        first_name="Jane",
        last_name="Doe",
        client_id=CLIENT_ID,
        login_provider=PROVIDER,
        email=EMAIL,
        external_id=SUB,
        session=session,
    )


@pytest.fixture(autouse=True)
def fake_blind_index():
    with patch(f"{MODULE}.email_blind_index", side_effect=blind_index) as mock:
        yield mock


@pytest.fixture
def select_by_login():
    with patch(
        f"{MODULE}.select_user_by_external_login", new=AsyncMock(return_value=None)
    ) as mock:
        yield mock


@pytest.fixture
def update_email():
    with patch(f"{MODULE}.update_person_email", new=AsyncMock()) as mock:
        yield mock


PERSON = PersonRecord(
    person_id=PERSON_ID, first_name="Jane", last_name="Doe", email=EMAIL
)


@pytest.fixture
def select_person():
    with patch(
        f"{MODULE}.select_person_by_email", new=AsyncMock(return_value=PERSON)
    ) as mock:
        yield mock


@pytest.fixture
def insert_person():
    with patch(f"{MODULE}.insert_person", new=AsyncMock(return_value=PERSON)) as mock:
        yield mock


@pytest.fixture
def select_by_person():
    with patch(
        f"{MODULE}.select_user_login_identity_by_person_and_client", new=AsyncMock()
    ) as mock:
        yield mock


@pytest.fixture
def insert_user():
    with patch(f"{MODULE}.insert_user", new=AsyncMock()) as mock:
        yield mock


class TestReturningUser:
    """The external login has been seen on this Client before."""

    async def test_found_by_external_login_without_email_lookup(
        self, select_by_login, update_email, select_person, insert_person, insert_user
    ):
        session = make_session()
        select_by_login.return_value = known_user()

        result = await call(session)

        assert result == VERIFIED
        select_by_login.assert_awaited_once_with(
            session=session,
            client_id=CLIENT_ID,
            login_provider=PROVIDER,
            external_id=SUB,
        )
        select_person.assert_not_awaited()
        insert_person.assert_not_awaited()
        insert_user.assert_not_awaited()
        update_email.assert_not_awaited()

    async def test_changed_email_keeps_user_and_updates_person(
        self, select_by_login, update_email, select_person, insert_person
    ):
        session = make_session()
        select_by_login.return_value = known_user(email="jane@oldco.example")

        result = await call(session)

        assert result == VERIFIED
        update_email.assert_awaited_once_with(
            session=session, person_id=PERSON_ID, email=EMAIL
        )
        session.begin_nested.assert_called_once()
        select_person.assert_not_awaited()
        insert_person.assert_not_awaited()

    async def test_changed_email_held_by_another_person_still_logs_in(
        self, select_by_login, update_email
    ):
        session = make_session()
        select_by_login.return_value = known_user(email="jane@oldco.example")
        update_email.side_effect = PersonEmailConflictError(person_id=PERSON_ID)

        result = await call(session)

        assert result == VERIFIED
        # The failed update was confined to its savepoint.
        [exc_type, _, _] = session.savepoint.__aexit__.await_args.args
        assert exc_type is PersonEmailConflictError


@pytest.mark.usefixtures("select_by_login", "select_person", "insert_person")
class TestFirstLogin:
    """The external login has not been seen on this Client; match by email."""

    async def test_inserts_user_in_savepoint(self, select_by_person, insert_user):
        session = make_session()
        select_by_person.return_value = None
        insert_user.return_value = IDENTITY

        result = await call(session)

        assert result == VERIFIED
        insert_user.assert_awaited_once_with(
            session=session,
            person_id=PERSON_ID,
            client_id=CLIENT_ID,
            client_type=ClientType.WEB_APP,
            login_provider=PROVIDER,
            external_id=SUB,
        )
        session.begin_nested.assert_called_once()
        session.savepoint.__aexit__.assert_awaited_once_with(None, None, None)

    async def test_uses_person_found_by_email(
        self, select_person, insert_person, select_by_person, insert_user
    ):
        session = make_session()
        select_by_person.return_value = None
        insert_user.return_value = IDENTITY

        await call(session)

        select_person.assert_awaited_once_with(session=session, email=EMAIL)
        insert_person.assert_not_awaited()

    async def test_inserts_person_when_email_is_new(
        self, select_person, insert_person, select_by_person, insert_user
    ):
        session = make_session()
        select_person.return_value = None
        select_by_person.return_value = None
        insert_user.return_value = IDENTITY

        result = await call(session)

        assert result == VERIFIED
        insert_person.assert_awaited_once_with(
            session=session, first_name="Jane", last_name="Doe", email=EMAIL
        )

    @pytest.mark.parametrize(
        ("login_provider", "external_id"),
        [
            pytest.param(PROVIDER, "other-google-sub", id="different-sub"),
            pytest.param("Microsoft", SUB, id="different-provider"),
            pytest.param(PROVIDER, None, id="stored-sub-null"),
            pytest.param(None, None, id="stored-login-null"),
        ],
    )
    async def test_rejects_email_match_bound_to_other_login(
        self, select_by_person, insert_user, login_provider, external_id
    ):
        session = make_session()
        select_by_person.return_value = login_identity(login_provider, external_id)

        with pytest.raises(ApplicationUserLoginMismatchError) as exc_info:
            await call(session)

        assert exc_info.value.user_id == USER_ID
        assert exc_info.value.client_id == CLIENT_ID
        insert_user.assert_not_awaited()


@pytest.mark.usefixtures("select_person", "insert_person")
class TestConcurrentFirstLogin:
    """insert_user lost a race against another request."""

    @pytest.mark.parametrize(
        "conflict",
        [
            pytest.param(
                UserPersonClientConflictError(person_id=PERSON_ID, client_id=CLIENT_ID),
                id="person-client",
            ),
            pytest.param(
                UserExternalLoginConflictError(
                    client_id=CLIENT_ID, login_provider=PROVIDER
                ),
                id="external-login",
            ),
        ],
    )
    async def test_returns_user_created_for_same_login(
        self, select_by_login, select_by_person, insert_user, conflict
    ):
        session = make_session()
        select_by_login.side_effect = [None, known_user()]
        select_by_person.return_value = None
        insert_user.side_effect = conflict

        result = await call(session)

        assert result == VERIFIED
        # The conflict propagated through the savepoint, so it was rolled back.
        [exc_type, _, _] = session.savepoint.__aexit__.await_args.args
        assert exc_type is type(conflict)

    async def test_rejects_user_created_for_other_login(
        self, select_by_login, select_by_person, insert_user
    ):
        session = make_session()
        select_by_login.side_effect = [None, None]
        select_by_person.side_effect = [None, login_identity(external_id="other")]
        insert_user.side_effect = UserPersonClientConflictError(
            person_id=PERSON_ID, client_id=CLIENT_ID
        )

        with pytest.raises(ApplicationUserLoginMismatchError):
            await call(session)

    async def test_reraises_conflict_when_reselects_find_nothing(
        self, select_by_login, select_by_person, insert_user
    ):
        session = make_session()
        select_by_login.side_effect = [None, None]
        select_by_person.side_effect = [None, None]
        insert_user.side_effect = UserPersonClientConflictError(
            person_id=PERSON_ID, client_id=CLIENT_ID
        )

        with pytest.raises(UserPersonClientConflictError):
            await call(session)


@pytest.mark.usefixtures("select_by_login", "select_by_person", "insert_user")
class TestConcurrentPersonInsert:
    """insert_person lost a race against another request for the same email."""

    async def test_uses_person_inserted_by_other_request(
        self, select_person, insert_person, select_by_person, insert_user
    ):
        session = make_session()
        select_person.side_effect = [None, PERSON]
        insert_person.side_effect = PersonEmailExistsError()
        select_by_person.return_value = None
        insert_user.return_value = IDENTITY

        result = await call(session)

        assert result == VERIFIED
        assert select_person.await_count == 2

    async def test_reraises_when_reselect_finds_nothing(
        self, select_person, insert_person, insert_user
    ):
        session = make_session()
        select_person.side_effect = [None, None]
        insert_person.side_effect = PersonEmailExistsError()

        with pytest.raises(PersonEmailExistsError):
            await call(session)

        insert_user.assert_not_awaited()
