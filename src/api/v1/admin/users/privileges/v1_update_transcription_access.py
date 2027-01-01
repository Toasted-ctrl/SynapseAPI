from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from database.session import get_db_session
from database.transcription import (
    TranscriptionAccessNotFoundError,
    update_transcription_access_by_user_id,
)
from database.user import UserNotFoundError, select_user_person_record_by_user_id

from .models import TranscriptionAccessRead, TranscriptionAccessUpdate

router = APIRouter()


@router.put(
    "/admin/users/{user_id}/privileges/transcription",
    tags=["Admin / User Privileges"],
    description="Enables or disables a User's access to the transcription functions. "
    "Requires Admin permissions.",
    response_model=TranscriptionAccessRead,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "User does not exist or has no transcription access record."
        },
    },
)
async def admin_update_transcription_access(
    user_id: UUID,
    payload: TranscriptionAccessUpdate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> TranscriptionAccessRead:
    try:
        await select_user_person_record_by_user_id(session=session, user_id=user_id)
    except UserNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    try:
        access = await update_transcription_access_by_user_id(
            session=session,
            user_id=user_id,
            has_access=payload.has_access,
            updated_by=admin.id,
        )
    except TranscriptionAccessNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    return TranscriptionAccessRead(**asdict(access))
