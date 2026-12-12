from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from database.schemas.clients import ClientSchema
from security.encryption import encrypt
from security.hash import get_hash_sha256

log = get_logger()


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


class ClientRecordAlreadyExistsError(ValueError):
    """Raised when a Client record already exists in the database."""

    pass


class InvalidKeyError(LookupError):
    """Raised when an API key does not match any active client record."""

    pass


class ClientNotFoundError(LookupError):
    """Raised when a Client cannot be found."""

    pass


class DeactivatedClientError(ValueError):
    """Raised when an API key is related to a deactivated Client."""

    pass


async def insert_client_record(
    session: AsyncSession, record: ClientRecordInsert
) -> ClientRecordSelect:
    """Inserts a new client record into the database.

    Checks if a client with the same client_name and owner_email already exists
    (using blind indexes). If it exists, returns the existing record. Otherwise,
    creates a new client with encrypted fields.

    Args:
        session: Async SQLAlchemy session
        record: ClientRecordInsert containing client data (plaintext fields will be encrypted)

    Returns:
        ClientRecordSelect with id set, and encrypted fields transformed to DB format
    """
    exists = (
        await session.execute(
            select(ClientSchema).where(
                ClientSchema.blind_index_client_name
                == get_hash_sha256(record.client_name),
                ClientSchema.blind_index_owner_email
                == get_hash_sha256(record.owner_email),
            )
        )
    ).scalar_one_or_none()
    if exists:
        raise ClientRecordAlreadyExistsError(
            f"Client already exists with ID {exists.id}"
        )
    c = ClientSchema(
        id=record.id if record.id else None,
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
    await session.flush()
    await session.refresh(c)
    log.info(f"Inserted new client with name {record.client_name}, ID {c.id}.")
    return ClientRecordSelect(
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
        id=c.id,
    )


async def select_client_identity_from_api_key(
    session: AsyncSession, api_key: str
) -> ClientIdentity:
    """Returns a ClientIdentity for a valid, active API key.

    Args:
        session: Async SQLAlchemy session
        api_key: The API key to look up

    Returns:
        ClientIdentity with the client's id and type

    Raises:
        InvalidKeyError: If no client matches the API key hash
        DeactivatedClientError: If the matching client is not active
    """
    api_key_hash = get_hash_sha256(api_key)
    try:
        c = (
            await session.execute(
                select(ClientSchema).where(ClientSchema.api_key_hash == api_key_hash)
            )
        ).scalar_one()
        if not c.is_active:
            log.warning(
                f"Deactivated Client with API key (hash prefix {api_key_hash[:10]})."
            )
            raise DeactivatedClientError("Deactivated Client")
    except NoResultFound:
        log.warning(f"Invalid API key (hash prefix {api_key_hash[:10]}).")
        raise InvalidKeyError("Invalid API key")
    log.debug(f"Returning ClientIdentity for client ID: '{c.id}'")
    return ClientIdentity(
        id=c.id,
        client_type=ClientType(c.client_type),
        encrypted_redirect_uri=c.encrypted_redirect_uri,
    )


async def select_client_identity_from_client_id(
    session: AsyncSession, client_id: UUID
) -> ClientIdentity:
    """Returns a ClientIdentity for a given client ID.

    Args:
        session: Async SQLAlchemy session
        client_id: The UUID of the client to look up

    Returns:
        ClientIdentity with the client's id, type, and encrypted redirect URI

    Raises:
        ClientNotFoundError: If no client matches the given ID
    """
    try:
        c = (
            await session.execute(
                select(ClientSchema).where(ClientSchema.id == client_id)
            )
        ).scalar_one()
    except NoResultFound:
        log.error(f"No Client found with ID '{client_id}'.")
        raise ClientNotFoundError(f"No Client found with ID {client_id}")
    return ClientIdentity(
        id=c.id,
        client_type=ClientType(c.client_type),
        encrypted_redirect_uri=c.encrypted_redirect_uri,
    )
