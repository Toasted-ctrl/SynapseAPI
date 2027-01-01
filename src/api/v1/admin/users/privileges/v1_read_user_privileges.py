from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from database.session import get_db_session

from ._user_privileges import ensure_user_found, load_user_privileges
from .models import UserPrivilegesRead

router = APIRouter()


@router.get(
    "/admin/users/{user_id}/privileges",
    tags=["Admin / User Privileges"],
    description="Returns all privileges of a User: transcription access and spend "
    "limit. A privilege the User has no record for is shown with its default: no "
    "transcription access, and a spend limit of $0 that is enforced. Requires Admin "
    "permissions.",
    response_model=UserPrivilegesRead,
    responses={status.HTTP_404_NOT_FOUND: {"description": "User does not exist."}},
    dependencies=[Depends(authorize_admin)],
)
async def admin_read_user_privileges(
    user_id: UUID,
    session: AsyncSession = Depends(get_db_session),
) -> UserPrivilegesRead:
    await ensure_user_found(session=session, user_id=user_id)
    return await load_user_privileges(session=session, user_id=user_id)
