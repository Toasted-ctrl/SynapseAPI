from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .schemas.administrators import AdministratorSchema

log = get_logger()


class AdminError(Exception):
    """Base exception for all Admin related errors."""


class NoAdminError(AdminError):
    """Raised when the User is not an Admin."""

    def __init__(self, user_id: UUID):
        self.user_id = user_id
        super().__init__(f"User {user_id} is not an Administrator")


class UserAdminConflictError(AdminError):
    """Raised when the User is already an Admin."""

    def __init__(self, user_id: UUID):
        self.user_id = user_id
        super().__init__(f"User {user_id} is already an Administrator")


@dataclass(frozen=True)
class UserAdminRecord:
    id: UUID
    is_super_admin: bool


async def select_user_admin_record_by_user_id(
    user_id: UUID, session: AsyncSession
) -> UserAdminRecord:
    """Returns the UserAdminRecord if the User is registered as an Admin.

    Raises:
        NoAdminError: If the User is not registered as an Admin.
    """

    # Primary key on AdministratorSchema.user_id, only .scalar_one_or_none() required.
    a = (
        await session.execute(
            select(AdministratorSchema).where(AdministratorSchema.user_id == user_id)
        )
    ).scalar_one_or_none()
    if not a:
        raise NoAdminError(user_id=user_id)
    return UserAdminRecord(id=a.user_id, is_super_admin=a.is_super_admin)


async def insert_user_admin_record(
    user_id: UUID, session: AsyncSession
) -> UserAdminRecord:
    """Adds a User as a basic Admin to the administrators table, enabling basic
    Administrator access.

    Raises:
        UserAdminConflictError: If the User is already registered as an Admin.
    """

    try:
        await select_user_admin_record_by_user_id(user_id=user_id, session=session)
    except NoAdminError as e:
        log.info(f"{str(e)}, inserting new Admin record...")
    else:
        # Runs if an Administrator record if found, no new Administrator record should be created.
        raise UserAdminConflictError(user_id=user_id)
    n = AdministratorSchema(user_id=user_id, is_super_admin=False)
    session.add(n)
    await session.flush()
    await session.refresh(n)
    log.info(f"{n.user_id} is now an Administrator.")
    return UserAdminRecord(id=n.user_id, is_super_admin=n.is_super_admin)
