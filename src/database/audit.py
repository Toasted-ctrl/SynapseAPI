from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from .schemas.audit import AUDIT_ADMIN_SETTING


async def set_audit_admin(session: AsyncSession, admin_id: UUID | None) -> None:
    """Records which Admin is making changes in the current transaction.

    The update audit trigger copies this into `updated_by`. Scoped to the
    transaction, so it is cleared on commit/rollback and never leaks to other
    requests sharing the pooled connection. None marks a system change.
    """
    await session.execute(
        select(
            func.set_config(
                AUDIT_ADMIN_SETTING, str(admin_id) if admin_id else "", True
            )
        )
    )
