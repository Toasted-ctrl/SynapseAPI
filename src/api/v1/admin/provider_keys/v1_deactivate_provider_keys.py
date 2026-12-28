from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from core.cache import clear_providers_cache
from database.provider_keys import (
    AIProviderKeyDeactivationError,
    AIProviderKeyNotFoundError,
    update_deactivate_provider_keys_by_provider_id,
)
from database.provider_records import ProviderNotFoundError
from database.session import get_db_session

from ._provider_lookup import select_provider_requiring_key
from .models import ProviderKeyDeactivationCreate, ProviderKeyDeactivationRead

router = APIRouter()


@router.post(
    "/admin/provider-keys/deactivate",
    tags=["Admin / Provider Keys"],
    description="Deactivate a Provider's API key without adding a new one, so the "
    "Provider can't be used until a new key is added. Fails if the Provider has "
    "no unexpired key. Requires Admin permissions.",
    response_model=ProviderKeyDeactivationRead,
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "description": "The Provider does not require an API key."
        },
        status.HTTP_404_NOT_FOUND: {"description": "Provider does not exist."},
        status.HTTP_409_CONFLICT: {
            "description": "The Provider has no unexpired API key to deactivate, "
            "or its key was deleted while deactivating."
        },
    },
)
async def admin_deactivate_provider_keys(
    payload: ProviderKeyDeactivationCreate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> ProviderKeyDeactivationRead:
    """Deactivate every unexpired API key of a Provider.

    The keys expire now and stay stored, for the audit trail. A new key can be
    added afterwards with POST /admin/provider-keys.

    Raises:
        HTTPException 404: If the Provider does not exist.
        HTTPException 400: If the Provider does not require an API key.
        HTTPException 409: If the Provider has no unexpired key, or its key was
            deleted by another request while deactivating.
    """
    provider = await select_provider_requiring_key(
        session=session, provider_id=payload.provider_id
    )
    try:
        result = await update_deactivate_provider_keys_by_provider_id(
            session=session,
            provider_id=provider.id,
            updated_by=admin.id,
        )
    except ProviderNotFoundError:
        # Deleted by another request since the check above.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Provider {payload.provider_id} does not exist.",
        )
    except AIProviderKeyNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Provider '{provider.name}' has no unexpired API key to "
            "deactivate.",
        )
    except AIProviderKeyDeactivationError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"The API key of Provider '{provider.name}' was changed by "
            "another request while deactivating. Try again.",
        )
    await clear_providers_cache()
    return ProviderKeyDeactivationRead(
        provider_id=result.provider_id,
        provider_name=provider.name,
        deactivated_count=result.deactivated_count,
        deactivated_at=result.deactivated_at,
    )
