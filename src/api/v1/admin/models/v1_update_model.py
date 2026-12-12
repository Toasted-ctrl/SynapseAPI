from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from core.model_types import model_config
from database.models import ProviderModelNotFoundError, update_provider_model
from database.session import get_db_session

from .models import ProviderModelRead, ProviderModelUpdate

router = APIRouter()


@router.patch(
    "/admin/models/{id}",
    tags=["Admin / Models"],
    description="Update a Provider model, e.g. enable or disable it with 'is_active'. "
    "Requires Admin permissions.",
    response_model=ProviderModelRead,
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Provider model does not exist."}
    },
)
async def admin_update_model(
    id: UUID,
    update: ProviderModelUpdate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> ProviderModelRead:
    try:
        updated = await update_provider_model(
            session=session,
            id=id,
            updated_by=admin.id,
            name=update.name,
            expertise=update.expertise,
            is_active=update.is_active,
        )
    except ProviderModelNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    model_config.invalidate(updated.provider_name)
    return ProviderModelRead(**asdict(updated))
