from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .schemas.message_run_content import MessageRunContentSchema

log = get_logger()


class MessageRunNotFoundError(LookupError):
    """Raised when a message run does not exist or was not started by the user."""


async def insert_message_run_content(
    session: AsyncSession,
    thread_id: UUID,
    user_id: UUID,
) -> UUID:
    """Registers a new message run in a thread.

    Args:
        session: Async database session. The insert is flushed (the id is read
            back via INSERT ... RETURNING) but not committed; committing is the
            caller's responsibility.
        thread_id: ID of the thread the run belongs to.
        user_id: ID of the user who started the run.

    Returns:
        The database-generated ID of the new run.
    """
    c = MessageRunContentSchema(
        thread_id=thread_id,
        user_id=user_id,
    )
    session.add(c)
    await session.flush()
    log.debug(f"Inserted message run content {c.id} for User {user_id}.")
    return c.id


async def select_message_run_thread_id_by_run_id(
    session: AsyncSession, run_id: UUID, user_id: UUID
) -> UUID:
    """Returns the ID of the thread that a user's message run belongs to.

    Args:
        session: Async database session.
        run_id: ID of the run to look up.
        user_id: ID of the user expected to have started the run.

    Raises:
        MessageRunNotFoundError: The run does not exist or belongs to another user.
            Both cases raise the same error so callers cannot use it to discover
            other users' run IDs.
    """
    thread_id = (
        await session.execute(
            select(MessageRunContentSchema.thread_id).where(
                MessageRunContentSchema.id == run_id,
                MessageRunContentSchema.user_id == user_id,
            )
        )
    ).scalar_one_or_none()
    if thread_id is None:
        log.info(f"Invalid run ID {run_id} for User {user_id}.")
        raise MessageRunNotFoundError("Invalid run ID")
    return thread_id
