from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from database.session import get_db_session
from database.transcription import select_transcription_access_status_by_user_id
from database.user import UserNotFoundError, select_user_person_record_by_user_id

from .models import TranscriptionAccessRead

router = APIRouter()


@router.get(
    "/admin/users/{user_id}/privileges/transcription",
    tags=["Admin / User Privileges"],
    description="Returns whether a User currently has access to the transcription "
    "functions. Requires Admin permissions.",
    response_model=TranscriptionAccessRead,
    responses={status.HTTP_404_NOT_FOUND: {"description": "User does not exist."}},
    dependencies=[Depends(authorize_admin)],
)
async def admin_read_transcription_access(
    user_id: UUID,
    session: AsyncSession = Depends(get_db_session),
) -> TranscriptionAccessRead:
    try:
        await select_user_person_record_by_user_id(session=session, user_id=user_id)
    except UserNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    has_access = await select_transcription_access_status_by_user_id(
        session=session, user_id=user_id
    )
    return TranscriptionAccessRead(user_id=user_id, has_access=has_access)
