from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from security.hash import get_hash_sha256
from security.secret import create_secret

from .schemas.user_person import UserSchema
from .schemas.user_sessions import UserSessionSchema

log = get_logger()


class InvalidSessionIdError(Exception):
    """Raised when a Session ID is not associated with an active session."""

    def __init__(self):
        super().__init__("Invalid Session ID")


@dataclass(frozen=True)
class WebUserSessionSelect:
    user_id: UUID


async def insert_session(
    session: AsyncSession,
    user_id: UUID,
) -> str:
    """Stages a new user session on the given session (not yet committed).

    Returns the raw session_id for the cookie; only its SHA-256 hash is stored.
    """
    session_id = create_secret()
    s = UserSessionSchema(session_id_hash=get_hash_sha256(session_id), user_id=user_id)
    session.add(s)
    log.debug(f"New session created for User '{user_id}'.")
    return session_id


async def select_user_web_session(
    session: AsyncSession, session_id: str
) -> WebUserSessionSelect:
    """Looks up an active session by its ID and returns the associated user_id.
    Raises InvalidSessionIdError if the session does not exist or has expired."""
    session_id_hash = get_hash_sha256(session_id)
    s = (
        await session.execute(
            select(UserSessionSchema).where(
                UserSessionSchema.session_id_hash == session_id_hash,
                UserSessionSchema.expires_at > datetime.now(UTC),
            )
        )
    ).scalar_one_or_none()
    if s is None:
        log.warning(f"Invalid Session ID (hash prefix {session_id_hash[:10]}).")
        raise InvalidSessionIdError()
    return WebUserSessionSelect(user_id=s.user_id)


async def delete_session_by_session_id(
    session: AsyncSession, session_id: str, client_id: UUID
) -> UUID:
    """Stages deletion of the session with the given ID (not yet committed), if its
    User belongs to the given Client. Expired sessions are deleted too.

    Returns the user_id of the deleted session. Raises InvalidSessionIdError if no
    session with that ID exists for a User of the Client."""
    session_id_hash = get_hash_sha256(session_id)
    user_id = (
        await session.execute(
            delete(UserSessionSchema)
            .where(
                UserSessionSchema.session_id_hash == session_id_hash,
                UserSessionSchema.user_id.in_(
                    select(UserSchema.id).where(UserSchema.client_id == client_id)
                ),
            )
            .returning(UserSessionSchema.user_id)
        )
    ).scalar_one_or_none()
    if user_id is None:
        log.warning(
            f"No session to delete for Client '{client_id}' "
            f"(hash prefix {session_id_hash[:10]})."
        )
        raise InvalidSessionIdError()
    log.debug(f"Deleted session of User '{user_id}'.")
    return user_id
