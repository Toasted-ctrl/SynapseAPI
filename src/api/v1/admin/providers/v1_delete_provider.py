from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from core.cache import clear_providers_cache
from core.model_types import model_config
from database.provider_records import (
    ProviderInUseError,
    ProviderNotFoundError,
    delete_provider_record_by_id,
)
from database.session import get_db_session

router = APIRouter()


@router.delete(
    "/admin/providers",
    tags=["Admin / Providers"],
    description="Delete a provider without models, e.g. one added by mistake. A "
    "provider with models is kept: set 'is_active' to false to block its use. "
    "Requires Admin permissions.",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Provider does not exist."},
        status.HTTP_409_CONFLICT: {
            "description": "The provider has models and can only be disabled."
        },
    },
    dependencies=[Depends(authorize_admin)],
)
async def admin_delete_provider(
    id: UUID = Query(description="The UUID of the provider to delete."),
    session: AsyncSession = Depends(get_db_session),
) -> None:
    """Delete a provider from the database by its ID.

    Args:
        id: The UUID of the provider to delete.
        session: The async SQLAlchemy session.

    Raises:
        HTTPException 404: If no provider with the given ID exists.
        HTTPException 409: If the provider still has models.
    """
    try:
        deleted = await delete_provider_record_by_id(id=id, session=session)
    except ProviderNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ProviderInUseError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    await clear_providers_cache()
    model_config.invalidate(deleted.name)
