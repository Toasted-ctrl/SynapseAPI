from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from core.cache import clear_providers_cache
from core.model_types import model_config
from database.provider_models import ProviderModelNotFoundError, delete_provider_model
from database.session import get_db_session

router = APIRouter()


@router.delete(
    "/admin/models/{id}",
    tags=["Admin / Models"],
    description="Remove a model from a Provider. To keep the record but block its use, "
    "set 'is_active' to false instead. Requires Admin permissions.",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Provider model does not exist."}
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
    await clear_providers_cache()
    model_config.invalidate(deleted.provider_name)
