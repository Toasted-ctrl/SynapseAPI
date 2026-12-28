from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from core.cache import clear_providers_cache
from database.provider_keys import (
    AIProviderKeyDeactivationError,
    AIProviderKeyNotFoundError,
    insert_rotated_provider_key_by_provider_id,
)
from database.provider_records import ProviderNotFoundError
from database.session import get_db_session

from ._provider_lookup import select_provider_requiring_key
from .models import ProviderKeyRead, ProviderKeyUpdate

router = APIRouter()


@router.put(
    "/admin/provider-keys/rotate/{provider_id}",
    tags=["Admin / Provider Keys"],
    description="Replace a Provider's API key with a new one. The Provider's "
    "unexpired key expires the moment the new key is stored. Fails if the "
    "Provider has no unexpired key: add one instead. Requires Admin permissions.",
    response_model=ProviderKeyRead,
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "description": "The Provider does not require an API key."
        },
        status.HTTP_404_NOT_FOUND: {"description": "Provider does not exist."},
        status.HTTP_409_CONFLICT: {
            "description": "The Provider has no unexpired API key to rotate, or "
            "its key was deleted while rotating."
        },
    },
)
async def admin_rotate_provider_key(
    provider_id: UUID,
    payload: ProviderKeyUpdate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> ProviderKeyRead:
    """Replace a Provider's unexpired API key with a new encrypted one.

    Every unexpired key of the Provider is deactivated and the new key is
    stored, in the request's transaction: if anything fails, no key changes.

    Raises:
        HTTPException 404: If the Provider does not exist.
        HTTPException 400: If the Provider does not require an API key.
        HTTPException 409: If the Provider has no unexpired key, or its key was
            deleted by another request while rotating.
    """
    provider = await select_provider_requiring_key(
        session=session, provider_id=provider_id
    )
    try:
        rotated = await insert_rotated_provider_key_by_provider_id(
            session=session,
            provider_id=provider.id,
            updated_by=admin.id,
            new_api_key=payload.api_key,
            expiry_days=payload.expiry_days,
        )
    except ProviderNotFoundError:
        # Deleted by another request since the check above.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Provider {provider_id} does not exist.",
        )
    except AIProviderKeyNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Provider '{provider.name}' has no unexpired API key to "
            "rotate. Add one with POST /admin/provider-keys instead.",
        )
    except AIProviderKeyDeactivationError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"The API key of Provider '{provider.name}' was changed by "
            "another request while rotating. Try again.",
        )
    await clear_providers_cache()
    return ProviderKeyRead(
        provider_id=rotated.provider_id,
        provider_name=provider.name,
        api_key_short=rotated.api_key_short,
        expires_at=rotated.expires_at,
        created_at=rotated.created_at,
    )
