from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from database.session import get_db_session
from database.transcription import (
    TranscriptionAccessConflictError,
    insert_transcription_access_by_user_id,
)
from database.user import UserNotFoundError, select_user_person_record_by_user_id

from .models import TranscriptionAccessGrantCreate, TranscriptionAccessRead

router = APIRouter()


@router.post(
    "/admin/user-privileges/transcription",
    tags=["Admin / User Privileges"],
    description="Grants a User access to the transcription functions. Requires Admin permissions.",
    response_model=TranscriptionAccessRead,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "User does not exist."},
        status.HTTP_409_CONFLICT: {
            "description": "The User already has a transcription access record."
        },
    },
)
async def admin_grant_transcription_access(
    payload: TranscriptionAccessGrantCreate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> TranscriptionAccessRead:
    try:
        await select_user_person_record_by_user_id(
            session=session, user_id=payload.user_id
        )
    except UserNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    try:
        access = await insert_transcription_access_by_user_id(
            session=session,
            user_id=payload.user_id,
            created_by=admin.id,
        )
    except TranscriptionAccessConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    return TranscriptionAccessRead(**asdict(access))
