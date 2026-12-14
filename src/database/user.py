from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import MultipleResultsFound, NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import config
from core.logging import get_logger
from database.client import ClientType
from database.schemas.clients import ClientSchema
from database.schemas.persons_users import PersonsT, UsersT
from security.encryption import decrypt
from security.hmac import hash_hmac

log = get_logger()


@dataclass(frozen=True)
class UserDetails:
    user_id: UUID
    person_id: UUID


async def get_user_by_user_id(
    session: AsyncSession, user_id: UUID
) -> UserDetails | None:
    """Retrieves a user by ID."""

    user = (
        await session.execute(select(UsersT).where(UsersT.id == user_id))
    ).scalar_one_or_none()

    if not user:
        return None

    return UserDetails(user_id=user.id, person_id=user.person_id)


@dataclass(frozen=True)
class UserClientDetails:
    """A User together with the Client (web app, CLI or service account)
    that the User belongs to."""

    user_id: UUID
    person_id: UUID
    client_id: UUID
    client_type: ClientType
    client_name: str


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
                UsersT.id.label("user_id"),
                UsersT.person_id.label("person_id"),
                ClientSchema.id.label("client_id"),
                ClientSchema.client_type.label("client_type"),
                ClientSchema.encrypted_client_name.label("encrypted_client_name"),
            )
            .join(PersonsT, UsersT.person_id == PersonsT.id)
            .join(ClientSchema, UsersT.api_key_id == ClientSchema.id)
            .where(PersonsT.blind_index_email == blind_index_email)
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


@dataclass(frozen=True)
class User:
    id: UUID


async def get_or_store_user(
    session: AsyncSession,
    person_id: UUID,
    api_key_id: UUID,
    client_type: ClientType,
    login_provider: str | None = None,
    external_id: str | None = None,
) -> User:

    if client_type is ClientType.WEB_APP and external_id is None:
        raise ValueError(
            "Unable to fetch or add User, if client_type = 'web_app', external_id must not be None"
        )

    stored_user = await session.scalar(
        select(UsersT)
        .where(
            UsersT.person_id == person_id,
            UsersT.api_key_id == api_key_id,
            UsersT.external_id == external_id,
            UsersT.login_provider == login_provider,
        )
        .limit(1)
    )
    if stored_user:
        log.info(
            f"User already exists, returning existing record: '{stored_user.id}'..."
        )
        return User(id=stored_user.id)

    new_user = UsersT(
        person_id=person_id,
        api_key_id=api_key_id,
        external_id=external_id,
        login_provider=login_provider,
    )

    session.add(new_user)
    await session.flush()

    log.info(f"Added User with id: {new_user.id}")

    return User(id=new_user.id)


@dataclass(frozen=True)
class UserIdentity:
    id: UUID


class UserNotFoundError(LookupError):
    """Raised when a User cannot be found."""


async def select_user_identity_from_user_id(
    session: AsyncSession, user_id: UUID
) -> UserIdentity:
    """Resolve a user identity directly by User ID.

    Raises UserNotFoundError if no User exists for the given ID.
    """
    user = (
        await session.execute(select(UsersT).where(UsersT.id == user_id))
    ).scalar_one_or_none()
    if user is None:
        raise UserNotFoundError(f"User with User ID '{user_id}' does not exist")
    return UserIdentity(id=user.id)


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
            await session.execute(select(UsersT).where(UsersT.api_key_id == client_id))
        ).scalar_one()
    except MultipleResultsFound as e:
        log.error(e)
        raise UserNotFoundError(
            "Multiple Users with same Client ID found. Please contact your administrator."
        )
    except NoResultFound:
        raise UserNotFoundError(f"User with Client ID '{client_id}' does not exist")
    return UserIdentity(id=user.id)
