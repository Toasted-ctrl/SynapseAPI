from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from core.cache import clear_providers_cache
from database.provider_keys import (
    AIProviderKeyConflictError,
    insert_provider_key_by_provider_id,
)
from database.provider_records import ProviderNotFoundError
from database.session import get_db_session

from ._provider_lookup import select_provider_requiring_key
from .models import ProviderKeyCreate, ProviderKeyRead

router = APIRouter()


@router.post(
    "/admin/provider-keys",
    tags=["Admin / Provider Keys"],
    description="Add an API key to a Provider. Fails if the Provider already has "
    "an unexpired key. Requires Admin permissions.",
    response_model=ProviderKeyRead,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "description": "The Provider does not require an API key."
        },
        status.HTTP_404_NOT_FOUND: {"description": "Provider does not exist."},
        status.HTTP_409_CONFLICT: {
            "description": "The Provider already has an unexpired API key."
        },
    },
)
async def admin_add_provider_key(
    payload: ProviderKeyCreate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> ProviderKeyRead:
    """Store an encrypted API key for a Provider.

    Raises:
        HTTPException 404: If the Provider does not exist.
        HTTPException 400: If the Provider does not require an API key.
        HTTPException 409: If the Provider already has an unexpired key.
    """
    provider = await select_provider_requiring_key(
        session=session, provider_id=payload.provider_id
    )
    try:
        created = await insert_provider_key_by_provider_id(
            session=session,
            provider_id=provider.id,
            api_key=payload.api_key,
            expiry_days=payload.expiry_days,
            created_by=admin.id,
        )
    except ProviderNotFoundError:
        # Deleted by another request since the check above.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Provider {payload.provider_id} does not exist.",
        )
    except AIProviderKeyConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    await clear_providers_cache()
    return ProviderKeyRead(
        provider_id=created.provider_id,
        provider_name=provider.name,
        api_key_short=created.api_key_short,
        expires_at=created.expires_at,
        created_at=created.created_at,
    )
