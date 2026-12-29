from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.user import authenticate_user
from core.logging import get_logger
from database.administrators import (
    NoAdminError,
    UserAdminRecord,
    select_user_admin_record_by_user_id,
)
from database.person import (
    PersonNotFoundError,
    PersonRecord,
    select_person_by_person_id,
)
from database.session import get_db_session
from database.transcription import (
    TranscriptionUserAccessError,
    select_user_transcription_access_by_user_id,
)
from database.user import UserIdentity

from .models import AuthenticatedUserRead

log = get_logger()


router = APIRouter()


@router.get(
    "/user/me",
    tags=["User"],
    response_model=AuthenticatedUserRead,
    description="Returns the user_id, first name, last name, email address and transcription access of the authenticated User.",
)
async def me(
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> AuthenticatedUserRead:
    a: UserAdminRecord | None = None
    try:
        p: PersonRecord = await select_person_by_person_id(
            session=session, person_id=user.person_id
        )
        a = await select_user_admin_record_by_user_id(
            user_id=user.user_id, session=session
        )
    except PersonNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Person not found"
        ) from e
    except NoAdminError as e:
        log.debug(str(e))

    has_transcription_access = False
    try:
        await select_user_transcription_access_by_user_id(
            session=session, user_id=user.user_id
        )
        has_transcription_access = True
    except TranscriptionUserAccessError as e:
        log.debug(str(e))

    return AuthenticatedUserRead(
        user_id=user.user_id,
        first_name=p.first_name,
        last_name=p.last_name,
        email=p.email,
        is_admin=True if a else False,
        is_super_admin=True if a and a.is_super_admin else False,
        has_transcription_access=has_transcription_access,
    )
