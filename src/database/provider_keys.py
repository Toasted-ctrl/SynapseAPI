"""Database operations for Provider-level API keys.

Provider keys are shared credentials configured once per Provider. They are
stored encrypted, and only the first 10 characters are kept in plaintext for
identification purposes.
"""

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from security.encryption import encrypt

from .provider_records import ProviderNotFoundError
from .schemas.provider_keys import ProviderKeySchema
from .schemas.provider_records import ProviderSchema

log = get_logger()


class AIProviderKeyConflictError(Exception):
    """Raised when the Provider already has an unexpired API key."""

    def __init__(self, provider_id: UUID):
        self.provider_id = provider_id
        super().__init__(f"Provider {provider_id} already has an unexpired API key")


@dataclass(frozen=True)
class AIProviderKeyRecord:
    """Plaintext view of a stored Provider API key.

    Attributes:
        provider_id: The Provider the key belongs to
        api_key_short: First 10 characters of the API key, for identification
        expires_at: When the key expires (naive UTC datetime)
        created_at: When the key was created (naive UTC datetime)
    """

    provider_id: UUID
    api_key_short: str
    expires_at: datetime
    created_at: datetime


async def _lock_provider_row(session: AsyncSession, provider_id: UUID) -> None:
    """Locks the Provider's row until the transaction ends, so keys for the same
    Provider are added one at a time.

    Raises:
        ProviderNotFoundError: If the Provider does not exist.
    """
    locked = (
        await session.execute(
            select(ProviderSchema.id)
            .where(ProviderSchema.id == provider_id)
            .with_for_update()
        )
    ).scalar_one_or_none()
    if locked is None:
        raise ProviderNotFoundError(provider_id=provider_id)


async def insert_provider_key_by_provider_id(
    session: AsyncSession,
    provider_id: UUID,
    api_key: str,
    expiry_days: int = 30,
    created_by: UUID | None = None,
) -> AIProviderKeyRecord:
    """Inserts a new encrypted API key for a Provider.

    The key is stored encrypted; only its first 10 characters are kept in
    plaintext (api_key_short). The expiry is set to now + expiry_days as a
    naive UTC datetime, matching the schema's timezone-naive column.

    Only unexpired keys count towards the conflict check: if the Provider's
    existing key has expired, a new key may be inserted. That depends on the current
    time, so it needs a query: a unique constraint can't enforce it. The Provider's
    row is locked first, so concurrent calls can't both pass the check. The lock is
    held until the caller's transaction ends.

    Args:
        session: The async database session
        provider_id: The Provider to attach the key to
        api_key: The plaintext API key; encrypted before storage
        expiry_days: Days until the key expires (default 30)
        created_by: The Admin inserting the key, recorded in created_by/updated_by

    Returns:
        An AIProviderKeyRecord with the stored key's non-secret fields

    Raises:
        ProviderNotFoundError: If the Provider does not exist
        AIProviderKeyConflictError: If the Provider already has an unexpired key
    """
    # Must be its own statement, before the check: the check then runs on a new
    # snapshot, which includes a key committed while waiting for the lock.
    await _lock_provider_row(session=session, provider_id=provider_id)
    now = datetime.now(UTC).replace(tzinfo=None)
    # limit(1): keys added directly in the database can leave several unexpired ones.
    exists = (
        await session.execute(
            select(ProviderKeySchema.id)
            .where(
                ProviderKeySchema.provider_id == provider_id,
                ProviderKeySchema.expires_at > now,
            )
            .limit(1)
        )
    ).scalar_one_or_none()
    if exists:
        raise AIProviderKeyConflictError(provider_id=provider_id)
    k = ProviderKeySchema(
        provider_id=provider_id,
        encrypted_api_key=encrypt(api_key),
        api_key_short=api_key[:10],
        expires_at=now + timedelta(days=expiry_days),
        created_by=created_by,
        updated_by=created_by,
    )
    session.add(k)
    # Also loads created_at, through INSERT ... RETURNING.
    await session.flush()
    log.debug(f"API key added for Provider {k.provider_id}, expires at {k.expires_at}.")
    return AIProviderKeyRecord(
        provider_id=k.provider_id,
        api_key_short=k.api_key_short,
        expires_at=k.expires_at,
        created_at=k.created_at,
    )
