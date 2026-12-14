from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from database.session import get_db_session
from database.user import select_users_by_email

from .models import AdminUserListRead, AdminUserRead

router = APIRouter()


@router.get(
    "/admin/user-spend/users",
    tags=["Admin / User Spend"],
    description="Find the User ID(s) registered with the given email address, "
    "together with the Client (web_app, user_cli or service_account) each User "
    "belongs to. Requires Admin permissions.",
    response_model=AdminUserListRead,
    dependencies=[Depends(authorize_admin)],
)
async def admin_get_users_by_email(
    email: str = Query(min_length=1, description="Email address to look up."),
    session: AsyncSession = Depends(get_db_session),
) -> AdminUserListRead:
    users = await select_users_by_email(session=session, email=email)
    return AdminUserListRead(
        users=[
            AdminUserRead(
                user_id=u.user_id,
                client_id=u.client_id,
                client_type=u.client_type,
                client_name=u.client_name,
            )
            for u in users
        ]
    )
