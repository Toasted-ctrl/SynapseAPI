from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from security.hash import get_hash_sha256
from security.secret import create_secret

from .schemas.user_sessions import SessionsT

log = get_logger()


async def post_session(
    session: AsyncSession,
    user_id: UUID,
) -> str:
    """Creates a new user session in the database and returns a session_id for the cookie."""
    log.debug(f"Creating new User session for User'{user_id}' ...")
    session_id = create_secret()
    ns = SessionsT(session_id_hash=get_hash_sha256(session_id), user_id=user_id)
    session.add(ns)
    log.debug(f"New session created for User '{user_id}'.")
    return session_id


@dataclass(frozen=True)
class WebUserSessionSelect:
    user_id: UUID


class InvalidSessionIdError(LookupError):
    """Raised when a Session ID is not associated with an active session."""

    pass


async def select_user_web_session(
    session: AsyncSession, session_id: str
) -> WebUserSessionSelect:
    """Looks up an active session by its ID and returns the associated user_id.
    Raises InvalidSessionID if the session does not exist or has expired."""
    session_id_hash = get_hash_sha256(session_id)
    s = (
        await session.execute(
            select(SessionsT).where(
                SessionsT.session_id_hash == session_id_hash,
                SessionsT.expiration_date > datetime.now(UTC),
            )
        )
    ).scalar_one_or_none()
    if s is None:
        log.warning(f"Invalid Session ID (hash prefix {session_id_hash[:10]}).")
        raise InvalidSessionIdError("Invalid Session ID")
    return WebUserSessionSelect(user_id=s.user_id)
