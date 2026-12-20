from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, MultipleResultsFound, NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import config
from core.logging import get_logger
from database.client import ClientType
from database.schemas.clients import ClientSchema
from database.schemas.user_person import PersonSchema, UserSchema
from security.encryption import decrypt
from security.hmac import hash_hmac

log = get_logger()


class UserError(Exception):
    """Base exception for User related errors."""


class UserNotFoundError(UserError):
    """Raised when a User cannot be found."""

    def __init__(self, user_id: UUID):
        self.user_id = user_id
        super().__init__(f"No User with User ID {user_id}")


class UserClientNotFoundError(UserError):
    """Raised when a User Client cannot be found."""

    def __init__(self, client_id: UUID):
        self.client_id = client_id
        super().__init__(f"No User with Client ID {client_id}")


class UserDuplicateClientError(UserError):
    """Raised when a duplicate User Client is found."""

    def __init__(self, client_id: UUID):
        self.client_id = client_id
        super().__init__(f"Duplicate Clients found with Client ID {client_id}")


class UserConflictError(UserError):
    """Base for a User insert that conflicts with an existing User."""


class UserPersonClientConflictError(UserConflictError):
    """Raised when a Person is already registered with a Client."""

    def __init__(self, person_id: UUID, client_id: UUID):
        self.person_id = person_id
        self.client_id = client_id
        super().__init__(
            f"User already exists: "
            f"person_id={self.person_id}, "
            f"client_id={self.client_id}"
        )


class UserExternalLoginConflictError(UserConflictError):
    """Raised when an external login is already bound to a User on a Client."""

    def __init__(self, client_id: UUID, login_provider: str | None):
        self.client_id = client_id
        self.login_provider = login_provider
        super().__init__(
            f"External login already bound to a User: "
            f"client_id={self.client_id}, "
            f"login_provider={self.login_provider}"
        )


USERS_PERSON_CLIENT_UQ = "uq_users_person_client"
USERS_CLIENT_LOGIN_UQ = "uq_users_client_login"


def _unique_violation_constraint(exc: IntegrityError) -> str | None:
    """The name of the unique constraint an IntegrityError violated, or None if
    it is not a unique violation.

    Matches Postgres SQLSTATE 23505 (unique_violation), distinguishing it from
    any other integrity violation (e.g. a foreign key violation). The constraint
    name is read from the driver's error: asyncpg exposes it as a direct
    attribute, psycopg via diag.
    """
    original = getattr(exc, "orig", None)
    if original is None:
        return None
    sqlstate = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
    if sqlstate != "23505":
        return None
    diag = getattr(original, "diag", None)
    return getattr(diag, "constraint_name", None) or getattr(
        original, "constraint_name", None
    )


@dataclass(frozen=True)
class UserIdentity:
    user_id: UUID
    person_id: UUID
    client_id: UUID


@dataclass(frozen=True)
class UserLoginIdentity:
    """A UserIdentity together with the external login it is bound to.

    login_provider and external_id are None for Users that do not log in
    through an external provider (e.g. CLI users and service accounts)."""

    user_id: UUID
    person_id: UUID
    client_id: UUID
    login_provider: str | None
    external_id: str | None


@dataclass(frozen=True)
class ExternalLoginUser:
    """A User found by its external login, with its Person's blind-indexed
    email so a changed email address can be detected without another query."""

    user_id: UUID
    person_id: UUID
    client_id: UUID
    blind_index_email: str


@dataclass(frozen=True)
class UserClientDetails:
    """A User together with the Client (web app, CLI or service account)
    that the User belongs to."""

    user_id: UUID
    person_id: UUID
    client_id: UUID
    client_type: ClientType
    client_name: str


async def ensure_user_exists(session: AsyncSession, user_id: UUID) -> None:
    """Verifies that a User with the given ID exists.

    Args:
        session: The async database session.
        user_id: The ID of the User to check.

    Raises:
        UserNotFoundError: If no User with the given ID exists.
    """
    exists = (
        await session.execute(select(UserSchema.id).where(UserSchema.id == user_id))
    ).scalar_one_or_none()
    if exists is None:
        raise UserNotFoundError(user_id=user_id)


async def select_user_person_record_by_user_id(
    session: AsyncSession, user_id: UUID
) -> UserIdentity:
    """Retrieves a UserIdentity by user_id. Raises UserNotFoundError if the User does not exist."""
    try:
        u = (
            await session.execute(
                select(UserSchema.id, UserSchema.person_id, UserSchema.client_id).where(
                    UserSchema.id == user_id
                )
            )
        ).one()
    except NoResultFound as e:
        raise UserNotFoundError(user_id=user_id) from e
    return UserIdentity(user_id=u.id, person_id=u.person_id, client_id=u.client_id)


async def select_users_by_email(
    session: AsyncSession, email: str
) -> list[UserClientDetails]:
    """Retrieves all Users whose Person has the given email address, together
    with the Client each User belongs to. A Person may have multiple Users
    (e.g. one per Client), so a list is returned."""
    blind_index_email = hash_hmac(content=email, key=config.BLIND_INDEX_HMAC_KEY)
    rows = (
        await session.execute(
            select(
                UserSchema.id.label("user_id"),
                UserSchema.person_id.label("person_id"),
                ClientSchema.id.label("client_id"),
                ClientSchema.client_type.label("client_type"),
                ClientSchema.encrypted_client_name.label("encrypted_client_name"),
            )
            .join(PersonSchema, UserSchema.person_id == PersonSchema.id)
            .join(ClientSchema, UserSchema.client_id == ClientSchema.id)
            .where(PersonSchema.blind_index_email == blind_index_email)
        )
    ).all()
    return [
        UserClientDetails(
            user_id=r.user_id,
            person_id=r.person_id,
            client_id=r.client_id,
            client_type=ClientType(r.client_type),
            client_name=decrypt(r.encrypted_client_name),
        )
        for r in rows
    ]


async def select_user_by_external_login(
    session: AsyncSession, client_id: UUID, login_provider: str, external_id: str
) -> ExternalLoginUser | None:
    """Retrieves the User bound to an external login (e.g. a Google sub) on a
    Client, or None if the external login has not been seen on that Client.

    (client_id, login_provider, external_id) is unique (uq_users_client_login),
    so at most one row can match.
    """
    u = (
        await session.execute(
            select(
                UserSchema.id,
                UserSchema.person_id,
                PersonSchema.blind_index_email,
            )
            .join(PersonSchema, UserSchema.person_id == PersonSchema.id)
            .where(
                UserSchema.client_id == client_id,
                UserSchema.login_provider == login_provider,
                UserSchema.external_id == external_id,
            )
        )
    ).one_or_none()
    if u is None:
        return None
    return ExternalLoginUser(
        user_id=u.id,
        person_id=u.person_id,
        client_id=client_id,
        blind_index_email=u.blind_index_email,
    )


async def select_user_login_identity_by_person_and_client(
    session: AsyncSession, person_id: UUID, client_id: UUID
) -> UserLoginIdentity | None:
    """Retrieves the User linking a Person to a Client, together with the
    external login it is bound to, or None if no such User exists.

    (person_id, client_id) is unique (uq_users_person_client), so at most one
    row can match.
    """
    u = (
        await session.execute(
            select(
                UserSchema.id, UserSchema.login_provider, UserSchema.external_id
            ).where(
                UserSchema.person_id == person_id,
                UserSchema.client_id == client_id,
            )
        )
    ).one_or_none()
    if u is None:
        return None
    return UserLoginIdentity(
        user_id=u.id,
        person_id=person_id,
        client_id=client_id,
        login_provider=u.login_provider,
        external_id=u.external_id,
    )


async def insert_user(
    session: AsyncSession,
    person_id: UUID,
    client_id: UUID,
    client_type: ClientType,
    login_provider: str | None = None,
    external_id: str | None = None,
) -> UserIdentity:
    """Inserts a new User linking a Person to a Client.

    The row is only flushed, not committed; the caller owns the transaction.

    Raises:
        ValueError: If client_type is WEB_APP and external_id is None.
        UserPersonClientConflictError: If a User for this (person_id, client_id)
            pair already exists.
        UserExternalLoginConflictError: If the external login is already bound
            to a User on this Client.
        IntegrityError: Any other integrity violation (e.g. a foreign key
            violation), re-raised unchanged.
    """
    if client_type is ClientType.WEB_APP and external_id is None:
        raise ValueError(
            "Unable to add User, if client_type = 'web_app', external_id must not be None"
        )
    u = UserSchema(
        person_id=person_id,
        client_id=client_id,
        external_id=external_id,
        login_provider=login_provider,
    )
    session.add(u)
    try:
        await session.flush()
    except IntegrityError as e:
        constraint = _unique_violation_constraint(e)
        if constraint == USERS_PERSON_CLIENT_UQ:
            raise UserPersonClientConflictError(
                person_id=person_id, client_id=client_id
            ) from e
        if constraint == USERS_CLIENT_LOGIN_UQ:
            raise UserExternalLoginConflictError(
                client_id=client_id, login_provider=login_provider
            ) from e
        raise
    return UserIdentity(user_id=u.id, person_id=u.person_id, client_id=u.client_id)


async def select_user_identity_from_client_id(
    session: AsyncSession, client_id: UUID
) -> UserIdentity:
    """Resolve a user identity by Client ID.

    For clients where one Client ID maps to exactly one user (e.g. service
    accounts); web apps with multiple users per client should use the User ID
    lookup instead. Raises UserNotFoundError if no User exists for the Client
    ID, or if multiple Users share it.
    """
    try:
        user = (
            await session.execute(
                select(UserSchema).where(UserSchema.client_id == client_id)
            )
        ).scalar_one()
    except MultipleResultsFound as e:
        log.error(e)
        raise UserDuplicateClientError(client_id=client_id)
    except NoResultFound:
        raise UserClientNotFoundError(client_id=client_id)
    return UserIdentity(
        user_id=user.id, person_id=user.person_id, client_id=user.client_id
    )
