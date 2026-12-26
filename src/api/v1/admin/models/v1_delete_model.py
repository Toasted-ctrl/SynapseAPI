from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from core.cache import clear_providers_cache
from core.model_types import model_config
from database.provider_models import (
    ProviderModelInUseError,
    ProviderModelNotFoundError,
    delete_provider_model,
)
from database.session import get_db_session

router = APIRouter()


@router.delete(
    "/admin/models/{id}",
    tags=["Admin / Models"],
    description="Remove a model that was never used, e.g. one added by mistake. A used "
    "model is kept for financial records: set 'is_active' to false to block its use. "
    "Requires Admin permissions.",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Provider model does not exist."},
        status.HTTP_409_CONFLICT: {
            "description": "The model has been used and can only be disabled."
        },
    },
    dependencies=[Depends(authorize_admin)],
)
async def admin_delete_model(
    id: UUID,
    session: AsyncSession = Depends(get_db_session),
) -> None:
    try:
        deleted = await delete_provider_model(session=session, id=id)
    except ProviderModelNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ProviderModelInUseError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    await clear_providers_cache()
    model_config.invalidate(deleted.provider_name)
