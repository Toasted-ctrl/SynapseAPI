from fastapi import Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from database.admin_users import NoAdminError, get_admin_user_by_user_id
from database.session import get_db_session
from database.user import UserIdentity

from .user import authenticate_user


async def authenticate_admin(
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> UserIdentity:
    """Verifies that the authenticated User is registered as an Admin.
    Returns the UserIdentity if so, else raises HTTPException with 403."""
    try:
        await get_admin_user_by_user_id(user_id=user.id, session=session)
    except NoAdminError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    return user


async def authenticate_super_admin(
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> UserIdentity:
    """Verifies that the authenticated User is registered as a Super Admin.
    Returns the UserIdentity if so, else raises HTTPException with 403."""
    try:
        admin = await get_admin_user_by_user_id(user_id=user.id, session=session)
        if not admin.is_super_admin:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"User {user.id} is not a Super Admin.",
            )
    except NoAdminError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    return user
