from fastapi import Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from database.administrators import (
    NoAdminError,
    UserAdminRecord,
    select_user_admin_record_by_user_id,
)
from database.session import get_db_session
from database.user import UserIdentity

from .user import authenticate_user


async def authorize_admin(
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> UserAdminRecord:
    """Verifies that the authenticated User is registered as an Admin.
    Returns the UserIdentity if so, else raises HTTPException with 403."""
    try:
        admin = await select_user_admin_record_by_user_id(
            user_id=user.user_id, session=session
        )
    except NoAdminError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    return admin


async def authorize_super_admin(
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> UserAdminRecord:
    """Verifies that the authenticated User is registered as a Super Admin.
    Returns the UserIdentity if so, else raises HTTPException with 403."""
    try:
        super_admin = await select_user_admin_record_by_user_id(
            user_id=user.user_id, session=session
        )
        if not super_admin.is_super_admin:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"User {user.user_id} is not a Super Admin.",
            )
    except NoAdminError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    return super_admin
