from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from ._integrity import is_unique_violation
from .schemas.administrators import AdministratorSchema

log = get_logger()

ADMINISTRATORS_PK = "administrators_pkey"


class NoAdminError(Exception):
    """Raised when the User is not an Admin."""

    def __init__(self, user_id: UUID):
        self.user_id = user_id
        super().__init__(f"User {user_id} is not an Administrator")


class UserAdminConflictError(Exception):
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
    user_id: UUID, session: AsyncSession, created_by: UUID | None = None
) -> UserAdminRecord:
    """Adds a User as a basic Admin to the administrators table, enabling basic
    Administrator access.

    The row is only flushed, not committed; the caller owns the transaction.

    Args:
        user_id: The ID of the User becoming an Admin.
        session: The async database session.
        created_by: The ID of the Admin adding the new Admin, or None for
            system-initiated changes. Stored in both created_by and updated_by.

    Raises:
        UserAdminConflictError: If the User is already registered as an Admin.
        IntegrityError: Any other integrity violation (e.g. a foreign key
            violation), re-raised unchanged.
    """

    n = AdministratorSchema(
        user_id=user_id,
        is_super_admin=False,
        created_by=created_by,
        updated_by=created_by,
    )
    session.add(n)
    try:
        await session.flush()
    except IntegrityError as e:
        if is_unique_violation(e, ADMINISTRATORS_PK):
            raise UserAdminConflictError(user_id=user_id) from e
        raise
    log.info(f"{user_id} is now an Administrator.")
    return UserAdminRecord(id=n.user_id, is_super_admin=n.is_super_admin)
