from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from database.schemas.clients import ClientsT
from security.encryption import encrypt
from security.hash import get_hash_sha256

log = get_logger()


@dataclass(frozen=True)
class ApplicationClient:
    id: UUID
    encrypted_redirect_uri: str


async def get_client_from_client_id(
    session: AsyncSession, client_id: UUID
) -> ApplicationClient:
    """Returns an ApplicationClient object based on a provided client_id.
    Raises LookupError if no Client is found."""

    client = (
        await session.execute(select(ClientsT).where(ClientsT.id == client_id))
    ).scalar_one_or_none()

    if not client:
        log.warning(f"Invalid Client ID: {client_id}")
        raise LookupError(f"Invalid Client ID: {client_id}")

    log.debug(f"Returning ApplicationClient object for Client ID: '{client_id}' ...")

    return ApplicationClient(
        id=client.id, encrypted_redirect_uri=client.encrypted_redirect_uri
    )


@dataclass(frozen=True)
class ClientRecord:
    api_key: str
    client_type: str
    require_jwt: bool
    is_active: bool
    require_external_id: bool
    owner_email: str
    client_name: str
    redirect_uri: str
    created_at: datetime | None = None
    updated_at: datetime | None = None
    id: UUID | None = None


class ClientRecordAlreadyExistsError(ValueError):
    """Raised when a Client record already exists in the database."""

    pass


async def insert_client_record(
    session: AsyncSession, record: ClientRecord
) -> ClientRecord:
    """Inserts a new client record into the database.

    Checks if a client with the same client_name and owner_email already exists
    (using blind indexes). If it exists, returns the existing record. Otherwise,
    creates a new client with encrypted fields.

    Args:
        session: Async SQLAlchemy session
        record: ClientRecord containing client data (plaintext fields will be encrypted)

    Returns:
        ClientRecord with id set, and encrypted fields transformed to DB format
    """
    exists = (
        await session.execute(
            select(ClientsT).where(
                ClientsT.blind_index_client_name == get_hash_sha256(record.client_name),
                ClientsT.blind_index_owner_email == get_hash_sha256(record.owner_email),
            )
        )
    ).scalar_one_or_none()
    if exists:
        raise ClientRecordAlreadyExistsError(
            f"Client already exists with ID {exists.id}"
        )
    c = ClientsT(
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
    return ClientRecord(
        api_key=record.api_key,
        client_type=c.client_type,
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
