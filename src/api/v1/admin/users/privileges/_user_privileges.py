from uuid import UUID

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from database.transcription import select_transcription_access_status_by_user_id
from database.user import UserNotFoundError, ensure_user_exists
from database.user_usage import select_user_spend_limit_by_user_id

from .models import TranscriptionAccessRead, UserPrivilegesRead, UserSpendLimitRead


async def ensure_user_found(session: AsyncSession, user_id: UUID) -> None:
    """Raises an HTTPException with 404 if no User with the given ID exists."""
    try:
        await ensure_user_exists(session=session, user_id=user_id)
    except UserNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e


async def load_user_privileges(
    session: AsyncSession, user_id: UUID
) -> UserPrivilegesRead:
    """Returns all privileges of the User, with the default for each privilege the
    User has no record for."""
    has_access = await select_transcription_access_status_by_user_id(
        session=session, user_id=user_id
    )
    spend_limit = await select_user_spend_limit_by_user_id(
        session=session, user_id=user_id
    )
    return UserPrivilegesRead(
        user_id=user_id,
        transcription=TranscriptionAccessRead(has_access=has_access),
        spend_limit=UserSpendLimitRead(
            spend_limit_usd=spend_limit.spend_limit_usd,
            has_limit=spend_limit.has_limit,
        ),
    )
