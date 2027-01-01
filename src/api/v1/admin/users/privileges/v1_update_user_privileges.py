from uuid import UUID

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from database.session import get_db_session
from database.transcription import (
    TranscriptionAccessConflictError,
    TranscriptionAccessNotFoundError,
    insert_transcription_access_by_user_id,
    update_transcription_access_by_user_id,
)
from database.user_usage import (
    UserSpendLimitConflictError,
    UserSpendLimitNotFoundError,
    insert_user_spend_limit_by_user_id,
    select_user_spend_limit_by_user_id,
    update_user_spend_limit_by_user_id,
)

from ._user_privileges import ensure_user_found, load_user_privileges
from .models import (
    TranscriptionAccessUpdate,
    UserPrivilegesRead,
    UserPrivilegesUpdate,
    UserSpendLimitUpdate,
)

router = APIRouter()


async def _set_transcription_access(
    session: AsyncSession,
    user_id: UUID,
    change: TranscriptionAccessUpdate,
    admin_id: UUID,
) -> None:
    """Updates the User's transcription access record, or creates it if there is
    none yet."""
    try:
        await update_transcription_access_by_user_id(
            session=session,
            user_id=user_id,
            has_access=change.has_access,
            updated_by=admin_id,
        )
        return
    except TranscriptionAccessNotFoundError:
        pass
    if not change.has_access:
        # Without a record the User has no access, so there is nothing to change.
        return
    try:
        async with session.begin_nested():
            await insert_transcription_access_by_user_id(
                session=session, user_id=user_id, created_by=admin_id
            )
    except TranscriptionAccessConflictError:
        # Another request created the record since the update above.
        await update_transcription_access_by_user_id(
            session=session,
            user_id=user_id,
            has_access=change.has_access,
            updated_by=admin_id,
        )


async def _set_spend_limit(
    session: AsyncSession,
    user_id: UUID,
    change: UserSpendLimitUpdate,
    admin_id: UUID,
) -> None:
    """Updates the given fields of the User's spend limit, or creates the spend limit
    if there is none yet. A new spend limit starts from the default the User has
    without one, with the given fields applied on top."""
    if change.spend_limit_usd is None and change.has_limit is None:
        return

    try:
        await update_user_spend_limit_by_user_id(
            session=session,
            user_id=user_id,
            spend_limit_usd=change.spend_limit_usd,
            has_limit=change.has_limit,
            updated_by=admin_id,
        )
        return
    except UserSpendLimitNotFoundError:
        pass
    default = await select_user_spend_limit_by_user_id(session=session, user_id=user_id)
    try:
        async with session.begin_nested():
            await insert_user_spend_limit_by_user_id(
                session=session,
                user_id=user_id,
                spend_limit_usd=(
                    default.spend_limit_usd
                    if change.spend_limit_usd is None
                    else change.spend_limit_usd
                ),
                has_limit=(
                    default.has_limit if change.has_limit is None else change.has_limit
                ),
                created_by=admin_id,
            )
    except UserSpendLimitConflictError:
        # Another request created the spend limit since the update above.
        await update_user_spend_limit_by_user_id(
            session=session,
            user_id=user_id,
            spend_limit_usd=change.spend_limit_usd,
            has_limit=change.has_limit,
            updated_by=admin_id,
        )


@router.patch(
    "/admin/users/{user_id}/privileges",
    tags=["Admin / User Privileges"],
    description="Changes a User's privileges. Only the privileges and fields that are "
    "sent are changed. A privilege the User has no record for yet is created, "
    "starting from its default. Returns all privileges of the User. Requires Admin "
    "permissions.",
    response_model=UserPrivilegesRead,
    responses={status.HTTP_404_NOT_FOUND: {"description": "User does not exist."}},
)
async def admin_update_user_privileges(
    user_id: UUID,
    payload: UserPrivilegesUpdate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> UserPrivilegesRead:
    await ensure_user_found(session=session, user_id=user_id)
    if payload.transcription is not None:
        await _set_transcription_access(
            session=session,
            user_id=user_id,
            change=payload.transcription,
            admin_id=admin.id,
        )
    if payload.spend_limit is not None:
        await _set_spend_limit(
            session=session,
            user_id=user_id,
            change=payload.spend_limit,
            admin_id=admin.id,
        )
    return await load_user_privileges(session=session, user_id=user_id)
