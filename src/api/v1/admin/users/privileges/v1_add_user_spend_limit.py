from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from database.session import get_db_session
from database.user import UserNotFoundError, select_user_person_record_by_user_id
from database.user_usage import (
    UserSpendLimitConflictError,
    insert_user_spend_limit_by_user_id,
)

from .models import UserSpendLimitCreate, UserSpendLimitRead

router = APIRouter()


@router.post(
    "/admin/users/{user_id}/privileges/spend-limit",
    tags=["Admin / User Privileges"],
    description="Configure a spend limit for a User. Requires Admin permissions.",
    response_model=UserSpendLimitRead,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "User does not exist."},
        status.HTTP_409_CONFLICT: {
            "description": "A spend limit is already configured for this User."
        },
    },
)
async def admin_add_user_spend_limit(
    user_id: UUID,
    limit: UserSpendLimitCreate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> UserSpendLimitRead:
    try:
        await select_user_person_record_by_user_id(session=session, user_id=user_id)
    except UserNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    try:
        created = await insert_user_spend_limit_by_user_id(
            session=session,
            user_id=user_id,
            spend_limit_usd=limit.spend_limit_usd,
            has_limit=limit.has_limit,
            created_by=admin.id,
        )
    except UserSpendLimitConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    return UserSpendLimitRead(**asdict(created))
