from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from security.encryption import encrypt
from security.hash import get_hash_sha256

from ._integrity import is_unique_violation
from .schemas.clients import ClientSchema

log = get_logger()


class ClientError(Exception):
    """Base exception for Client related errors."""


class ClientConflictError(ClientError):
    """Raised when a Client with the same ID, API key, or name and owner already exists."""

    def __init__(self, client_name: str, client_id: UUID | None = None):
        self.client_name = client_name
        self.client_id = client_id
        unique_fields = []
        if client_id is not None:
            unique_fields.append(f"ID '{client_id}'")
        unique_fields.append(f"name '{client_name}' for the same owner")
        unique_fields.append("the same API key")
        super().__init__(f"Client with {' or '.join(unique_fields)} already exists")


class ClientNotFoundError(ClientError):
    """Raised when a Client cannot be found."""

    def __init__(self, client_id: UUID):
        self.client_id = client_id
        super().__init__(f"No Client with ID {client_id}")


class InvalidKeyError(ClientError):
    """Raised when an API key does not belong to any Client."""

    def __init__(self) -> None:
        super().__init__("Invalid API key")


class DeactivatedClientError(ClientError):
    """Raised when an API key belongs to a deactivated Client.

    The message is returned to API callers, so it leaves out the Client ID."""

    def __init__(self, client_id: UUID):
        self.client_id = client_id
        super().__init__("Client is deactivated")


class ClientType(str, Enum):
    WEB_APP = "web_app"
    USER_CLI = "user_cli"
    SERVICE_ACCOUNT = "service_account"


@dataclass(frozen=True)
class ClientRecordInsert:
    api_key: str
    client_type: str
    require_jwt: bool
    is_active: bool
    require_external_id: bool
    owner_email: str
    client_name: str
    redirect_uri: str | None = None
    id: UUID | None = None


@dataclass(frozen=True)
class ClientRecordSelect:
    id: UUID
    api_key: str
    client_type: ClientType
    require_jwt: bool
    is_active: bool
    require_external_id: bool
    owner_email: str
    client_name: str
    created_at: datetime
    updated_at: datetime
    redirect_uri: str | None = None


@dataclass(frozen=True)
class ClientIdentity:
    id: UUID
    client_type: ClientType
    encrypted_redirect_uri: str | None


def _to_identity(client: ClientSchema) -> ClientIdentity:
    return ClientIdentity(
        id=client.id,
        client_type=ClientType(client.client_type),
        encrypted_redirect_uri=client.encrypted_redirect_uri,
    )


async def insert_client_record(
    session: AsyncSession, record: ClientRecordInsert
) -> ClientRecordSelect:
    """Inserts a new Client, encrypting its owner email, name and redirect URI.

    Uniqueness is enforced by the database, so there is no separate existence check.
    Wrap the call in a savepoint (session.begin_nested()) to keep using the session
    after a conflict.

    Args:
        session: Async SQLAlchemy session.
        record: The Client to insert, in plaintext. Its ID is generated when None.

    Returns:
        The inserted Client, in plaintext, including its ID and timestamps.

    Raises:
        ClientConflictError: If a Client with the same ID, API key, or combination of
            name and owner email already exists.
        IntegrityError: Any other integrity violation, re-raised unchanged.
    """
    c = ClientSchema(
        id=record.id,
        api_key_hash=get_hash_sha256(record.api_key),
        client_type=record.client_type,
        require_jwt=record.require_jwt,
        is_active=record.is_active,
        require_external_id=record.require_external_id,
        encrypted_owner_email=encrypt(record.owner_email),
        encrypted_client_name=encrypt(record.client_name),
        encrypted_redirect_uri=encrypt(record.redirect_uri)
        if record.redirect_uri
        else None,
        blind_index_client_name=get_hash_sha256(record.client_name),
        blind_index_owner_email=get_hash_sha256(record.owner_email),
    )
    session.add(c)
    try:
        # Also loads created_at and updated_at, through INSERT ... RETURNING.
        await session.flush()
    except IntegrityError as e:
        # Any unique constraint: re-inserting a Client violates several at once, and
        # Postgres only reports the first.
        if is_unique_violation(e):
            raise ClientConflictError(
                client_name=record.client_name, client_id=record.id
            ) from e
        raise
    log.info(f"Inserted new Client with name '{record.client_name}', ID {c.id}.")
    return ClientRecordSelect(
        id=c.id,
        api_key=record.api_key,
        client_type=ClientType(c.client_type),
        require_jwt=c.require_jwt,
        is_active=c.is_active,
        require_external_id=c.require_external_id,
        owner_email=record.owner_email,
        client_name=record.client_name,
        redirect_uri=record.redirect_uri,
        created_at=c.created_at,
        updated_at=c.updated_at,
    )


async def select_client_identity_by_api_key(
    session: AsyncSession, api_key: str
) -> ClientIdentity:
    """Returns the ClientIdentity of the active Client that the API key belongs to.

    Raises:
        InvalidKeyError: If the API key does not belong to any Client.
        DeactivatedClientError: If the Client is not active.
    """
    api_key_hash = get_hash_sha256(api_key)
    c = (
        await session.execute(
            select(ClientSchema).where(ClientSchema.api_key_hash == api_key_hash)
        )
    ).scalar_one_or_none()
    if not c:
        log.warning(f"Invalid API key (hash prefix {api_key_hash[:10]}).")
        raise InvalidKeyError()
    if not c.is_active:
        log.warning(
            f"API key (hash prefix {api_key_hash[:10]}) belongs to deactivated "
            f"Client {c.id}."
        )
        raise DeactivatedClientError(client_id=c.id)
    log.debug(f"Returning ClientIdentity for Client {c.id}.")
    return _to_identity(c)


async def select_client_identity_by_client_id(
    session: AsyncSession, client_id: UUID
) -> ClientIdentity:
    """Returns the ClientIdentity of the Client with the given ID, active or not.

    Raises:
        ClientNotFoundError: If no Client has this ID.
    """
    c = (
        await session.execute(select(ClientSchema).where(ClientSchema.id == client_id))
    ).scalar_one_or_none()
    if not c:
        log.error(f"No Client with ID {client_id}.")
        raise ClientNotFoundError(client_id=client_id)
    return _to_identity(c)
