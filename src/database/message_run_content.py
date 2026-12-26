from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .schemas.message_run_content import MessageRunContentSchema

log = get_logger()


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
