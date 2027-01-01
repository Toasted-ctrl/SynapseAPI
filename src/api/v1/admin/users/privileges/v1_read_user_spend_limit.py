from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from database.session import get_db_session
from database.user import UserNotFoundError, select_user_person_record_by_user_id
from database.user_usage import select_user_spend_limit_by_user_id

from .models import UserSpendLimitRead

router = APIRouter()


@router.get(
    "/admin/users/{user_id}/privileges/spend-limit",
    tags=["Admin / User Privileges"],
    description="Get a User's current spend limit. If no limit is configured, a "
    "restricted limit of $0 (has_limit=True) is returned. Requires Admin permissions.",
    response_model=UserSpendLimitRead,
    dependencies=[Depends(authorize_admin)],
    responses={status.HTTP_404_NOT_FOUND: {"description": "User does not exist."}},
)
async def admin_get_user_spend_limit(
    user_id: UUID,
    session: AsyncSession = Depends(get_db_session),
) -> UserSpendLimitRead:
    try:
        await select_user_person_record_by_user_id(session=session, user_id=user_id)
    except UserNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    limit = await select_user_spend_limit_by_user_id(session=session, user_id=user_id)
    return UserSpendLimitRead(**asdict(limit))
