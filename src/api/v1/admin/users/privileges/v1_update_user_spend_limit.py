from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from database.session import get_db_session
from database.user import UserNotFoundError, select_user_person_record_by_user_id
from database.user_usage import (
    UserSpendLimitNotFoundError,
    update_user_spend_limit_by_user_id,
)

from .models import UserSpendLimitRead, UserSpendLimitUpdate

router = APIRouter()


@router.patch(
    "/admin/users/{user_id}/privileges/spend-limit",
    tags=["Admin / User Privileges"],
    description="Update a User's spend limit, e.g. raise the limit or disable it with "
    "'has_limit'. Requires Admin permissions.",
    response_model=UserSpendLimitRead,
    responses={
        status.HTTP_404_NOT_FOUND: {
            "description": "User or spend limit does not exist."
        }
    },
)
async def admin_update_user_spend_limit(
    user_id: UUID,
    update: UserSpendLimitUpdate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> UserSpendLimitRead:
    try:
        await select_user_person_record_by_user_id(session=session, user_id=user_id)
    except UserNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    try:
        updated = await update_user_spend_limit_by_user_id(
            session=session,
            user_id=user_id,
            spend_limit_usd=update.spend_limit_usd,
            has_limit=update.has_limit,
            updated_by=admin.id,
        )
    except UserSpendLimitNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    return UserSpendLimitRead(**asdict(updated))
