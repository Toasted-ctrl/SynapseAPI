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
from sqlalchemy.orm.exc import StaleDataError

from core.logging import get_logger
from security.encryption import encrypt

from ._audit import set_audit_admin
from .provider_records import ProviderNotFoundError
from .schemas.provider_keys import ProviderKeySchema
from .schemas.provider_records import ProviderSchema

log = get_logger()


class AIProviderKeyConflictError(Exception):
    """Raised when the Provider already has an unexpired API key."""

    def __init__(self, provider_id: UUID):
        self.provider_id = provider_id
        super().__init__(f"Provider {provider_id} already has an unexpired API key")


class AIProviderKeyNotFoundError(Exception):
    """Raised when the API key for the Provider cannot be found."""

    def __init__(self, provider_id: UUID):
        self.provider_id = provider_id
        super().__init__(f"Could not locate API key for Provider {provider_id}")


class AIProviderKeyDeactivationError(Exception):
    """Raised when a Provider's API key could not be deactivated."""

    def __init__(self, provider_key_id: UUID):
        self.provider_key_id = provider_key_id
        super().__init__(
            f"Could not deactivate Provider key with Key ID {provider_key_id}"
        )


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


@dataclass(frozen=True)
class AIProviderKeyDeactivationRecord:
    """Result of deactivating a Provider's API keys.

    Attributes:
        provider_id: The Provider whose keys were deactivated
        deactivated_count: How many unexpired keys were deactivated
        deactivated_at: When they stopped working (naive UTC datetime)
    """

    provider_id: UUID
    deactivated_count: int
    deactivated_at: datetime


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


async def _update_deactivate_provider_key(
    session: AsyncSession,
    key: ProviderKeySchema,
    now: datetime,
) -> None:
    """Deactivates a Provider API key by making it expire at now.

    A key is active while expires_at > now, so expiring it at exactly now
    deactivates it, and a replacement key can start at the same moment.

    The audit trigger fills in updated_by, updated_at and updated_by_role: call
    set_audit_admin first to record the Admin. As with
    _select_active_provider_keys, call _lock_provider_row first.

    Args:
        session: The async database session
        key: The key to deactivate, as returned by _select_active_provider_keys
        now: The current time as a naive UTC datetime

    Raises:
        AIProviderKeyDeactivationError: If the key's row no longer exists
    """
    key.expires_at = now
    # Flushed here so a failure surfaces in this function. StaleDataError: the
    # UPDATE matched no row, because the key was deleted after it was selected
    # (deleting a key doesn't take the Provider row lock).
    try:
        await session.flush()
    except StaleDataError as e:
        raise AIProviderKeyDeactivationError(provider_key_id=key.id) from e
    # Not updated_at: the trigger sets it, so reading it would lazy-load, which
    # fails under asyncio.
    log.debug(f"API key {key.id} for Provider {key.provider_id} deactivated.")


async def _select_active_provider_keys(
    session: AsyncSession,
    provider_id: UUID,
    now: datetime,
) -> list[ProviderKeySchema]:
    """Selects all of the Provider's active (unexpired) API keys.

    Normally there is at most one, but keys added directly in the database can
    leave several; all of them are returned, so the caller can expire them all.

    Call _lock_provider_row first: without the lock, a concurrent transaction
    can add a key between this read and the caller's write.

    Args:
        session: The async database session
        provider_id: The Provider whose keys to select
        now: The current time as a naive UTC datetime; keys expiring after it
            are active. The caller passes it so that its own writes use the same
            time.

    Returns:
        The active keys' ORM rows, newest first; never empty

    Raises:
        AIProviderKeyNotFoundError: If the Provider has no unexpired key
    """
    keys = (
        (
            await session.execute(
                select(ProviderKeySchema)
                .where(
                    ProviderKeySchema.provider_id == provider_id,
                    ProviderKeySchema.expires_at > now,
                )
                .order_by(ProviderKeySchema.created_at.desc())
            )
        )
        .scalars()
        .all()
    )
    if not keys:
        raise AIProviderKeyNotFoundError(provider_id=provider_id)
    log.debug(f"Located {len(keys)} active key(s) for Provider {provider_id}.")
    return list(keys)


async def _insert_provider_key(
    session: AsyncSession,
    provider_id: UUID,
    api_key: str,
    now: datetime,
    expiry_days: int,
    created_by: UUID | None,
) -> AIProviderKeyRecord:
    """Inserts an encrypted API key for a Provider, without any checks.

    The callers lock the Provider's row and deal with its active keys first:
    this only builds the row, adds it and flushes it.

    Args:
        session: The async database session
        provider_id: The Provider to attach the key to
        api_key: The plaintext API key; encrypted before storage, and its first
            10 characters kept in plaintext (api_key_short)
        now: The current time as a naive UTC datetime; the key expires at
            now + expiry_days
        expiry_days: Days until the key expires
        created_by: The Admin inserting the key, recorded in created_by/updated_by

    Returns:
        An AIProviderKeyRecord with the stored key's non-secret fields
    """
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
    # No log here: each caller logs the action once, at INFO, with the Admin.
    return AIProviderKeyRecord(
        provider_id=k.provider_id,
        api_key_short=k.api_key_short,
        expires_at=k.expires_at,
        created_at=k.created_at,
    )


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
    new = await _insert_provider_key(
        session=session,
        provider_id=provider_id,
        api_key=api_key,
        now=now,
        expiry_days=expiry_days,
        created_by=created_by,
    )
    by = f"Admin {created_by}" if created_by else "the system"
    log.info(
        f"API key added for Provider {provider_id} by {by}, "
        f"expires at {new.expires_at}."
    )
    return new


async def insert_rotated_provider_key_by_provider_id(
    session: AsyncSession,
    provider_id: UUID,
    updated_by: UUID,
    new_api_key: str,
    expiry_days: int = 30,
) -> AIProviderKeyRecord:
    """Replaces a Provider's active API key with a new one.

    Every unexpired key of the Provider is deactivated (it expires at now), and
    the new key is inserted, starting at that same moment. Normally there is one
    such key, but keys added directly in the database can leave several, and
    all of them are deactivated.

    A Provider with no unexpired key can't be rotated: use
    insert_provider_key_by_provider_id to give it a key instead.

    The Provider's row is locked first, so concurrent rotations and inserts for
    the same Provider run one at a time. Nothing is committed: if any step
    raises, the caller rolls back and no key has changed.

    Args:
        session: The async database session
        provider_id: The Provider whose key to rotate
        updated_by: The Admin rotating the key, recorded by the audit trigger on
            the deactivated keys and in created_by/updated_by of the new key
        new_api_key: The plaintext new API key; encrypted before storage
        expiry_days: Days until the new key expires (default 30)

    Returns:
        An AIProviderKeyRecord with the new key's non-secret fields

    Raises:
        ProviderNotFoundError: If the Provider does not exist
        AIProviderKeyNotFoundError: If the Provider has no unexpired key
        AIProviderKeyDeactivationError: If an old key's row was deleted while
            rotating
    """
    await set_audit_admin(session=session, admin_id=updated_by)
    await _lock_provider_row(session=session, provider_id=provider_id)
    now = datetime.now(UTC).replace(tzinfo=None)
    old = await _select_active_provider_keys(
        session=session, provider_id=provider_id, now=now
    )
    for key in old:
        await _update_deactivate_provider_key(session=session, key=key, now=now)
    new = await _insert_provider_key(
        session=session,
        provider_id=provider_id,
        api_key=new_api_key,
        now=now,
        expiry_days=expiry_days,
        created_by=updated_by,
    )
    log.info(
        f"Admin {updated_by} rotated the API key for Provider {provider_id}, "
        f"new key expires at {new.expires_at}; deactivated {len(old)} old key(s)."
    )
    return new


async def update_deactivate_provider_keys_by_provider_id(
    session: AsyncSession,
    provider_id: UUID,
    updated_by: UUID,
) -> AIProviderKeyDeactivationRecord:
    """Deactivates a Provider's API keys without adding a new one.

    Every unexpired key of the Provider expires at now, so the Provider can't be
    used until an Admin adds a new key with insert_provider_key_by_provider_id.
    The rows are kept, for the audit trail.

    Like rotation, this fails when the Provider has no unexpired key. The
    Provider's row is locked first, so it can't run at the same time as a
    rotation or insert for the same Provider. Nothing is committed: if any step
    raises, the caller rolls back and no key has changed.

    Args:
        session: The async database session
        provider_id: The Provider whose keys to deactivate
        updated_by: The Admin deactivating the keys, recorded by the audit
            trigger

    Returns:
        An AIProviderKeyDeactivationRecord with how many keys were deactivated,
        and when

    Raises:
        ProviderNotFoundError: If the Provider does not exist
        AIProviderKeyNotFoundError: If the Provider has no unexpired key
        AIProviderKeyDeactivationError: If a key's row was deleted while
            deactivating
    """
    await set_audit_admin(session=session, admin_id=updated_by)
    await _lock_provider_row(session=session, provider_id=provider_id)
    now = datetime.now(UTC).replace(tzinfo=None)
    keys = await _select_active_provider_keys(
        session=session, provider_id=provider_id, now=now
    )
    for key in keys:
        await _update_deactivate_provider_key(session=session, key=key, now=now)
    log.info(
        f"Admin {updated_by} deactivated {len(keys)} API key(s) for Provider "
        f"{provider_id}."
    )
    return AIProviderKeyDeactivationRecord(
        provider_id=provider_id,
        deactivated_count=len(keys),
        deactivated_at=now,
    )
