from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from core.cache import clear_providers_cache
from core.model_types import model_config
from database.provider_records import (
    ProviderConflictError,
    ProviderNotFoundError,
    update_provider_record,
)
from database.session import get_db_session

from .models import ProviderRead, ProviderUpdate

router = APIRouter()


@router.patch(
    "/admin/providers/{provider_id}",
    tags=["Admin / Providers"],
    description="Update a provider, e.g. enable or disable it with 'is_active', "
    "change its 'base_url' or switch 'use_responses_api'. Requires Admin permissions.",
    response_model=ProviderRead,
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Provider does not exist."},
        status.HTTP_409_CONFLICT: {
            "description": "Another provider already uses this base URL."
        },
    },
)
async def admin_update_provider(
    provider_id: UUID,
    payload: ProviderUpdate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> ProviderRead:
    try:
        updated = await update_provider_record(
            session=session,
            id=provider_id,
            base_url=payload.base_url,
            use_responses_api=payload.use_responses_api,
            is_active=payload.is_active,
            updated_by=admin.id,
        )
    except ProviderNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ProviderConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    await clear_providers_cache()
    model_config.invalidate(updated.name)
    return ProviderRead(**asdict(updated))
