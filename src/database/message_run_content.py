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
    c = MessageRunContentSchema(
        thread_id=thread_id,
        user_id=user_id,
    )
    session.add(c)
    await session.flush()
    await session.refresh(c)
    log.debug(f"Inserted message run content {c.id} for user {user_id}")
    return c.id
