from dataclasses import dataclass
from uuid import UUID

from fastapi import Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from database.admin_users import NoAdminError, get_admin_user_by_user_id
from database.session import get_db_session
from database.user import UserIdentity

from .user import authenticate_user


@dataclass(frozen=True)
class VerifiedAdmin:
    id: UUID


async def authenticate_admin(
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> VerifiedAdmin:
    try:
        admin = await get_admin_user_by_user_id(user_id=user.id, session=session)
    except NoAdminError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    return VerifiedAdmin(id=admin.user_id)


@dataclass(frozen=True)
class VerifiedSuperAdmin:
    id: UUID


async def authenticate_super_admin(
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> VerifiedSuperAdmin:
    try:
        admin = await get_admin_user_by_user_id(user_id=user.id, session=session)
        if not admin.is_super_admin:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"User {user.id} is not a Super Admin.",
            )
    except NoAdminError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    return VerifiedSuperAdmin(id=admin.user_id)
