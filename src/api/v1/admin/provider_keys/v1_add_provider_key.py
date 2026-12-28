from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from core.cache import clear_providers_cache
from database.provider_configurations import select_all_provider_configurations
from database.provider_keys import (
    AIProviderKeyConflictError,
    insert_provider_key_by_provider_id,
)
from database.provider_records import ProviderNotFoundError
from database.session import get_db_session

from .models import (
    ProviderKeyCreate,
    ProviderKeyRead,
    ProviderKeyStatusListRead,
    ProviderKeyStatusRead,
)

router = APIRouter()


@router.get(
    "/admin/providers/keys",
    tags=["Admin / Providers"],
    description="Get the API key status of every Provider. Only unexpired keys "
    "count as configured. Requires Admin permissions.",
    response_model=ProviderKeyStatusListRead,
    dependencies=[Depends(authorize_admin)],
)
async def admin_get_provider_keys(
    session: AsyncSession = Depends(get_db_session),
) -> ProviderKeyStatusListRead:
    """List every Provider with its unexpired API key, if any.

    Providers without an unexpired key are included with the key fields set to
    None. The encrypted key itself is never returned.
    """
    registry = await select_all_provider_configurations(
        session=session, include_inactive=True
    )
    return ProviderKeyStatusListRead(
        providers=[
            ProviderKeyStatusRead(
                provider_id=p.id,
                provider_name=p.name,
                requires_api_key=p.requires_api_key,
                api_key_configured=p.api_key_configured,
                api_key_id=p.api_key_id,
                api_key_short=p.api_key_short,
                expires_at=p.api_key_expiry_date,
            )
            for p in registry
        ]
    )


@router.post(
    "/admin/providers/keys",
    tags=["Admin / Providers"],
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
    key: ProviderKeyCreate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> ProviderKeyRead:
    """Store an encrypted API key for a Provider.

    provider_keys has no foreign key to provider_records, so the Provider's
    existence is checked here before inserting.

    Raises:
        HTTPException 404: If the Provider does not exist.
        HTTPException 400: If the Provider does not require an API key.
        HTTPException 409: If the Provider already has an unexpired key.
    """
    registry = await select_all_provider_configurations(
        session=session, include_inactive=True
    )
    provider = next((p for p in registry if p.id == key.provider_id), None)
    if provider is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Provider {key.provider_id} does not exist.",
        )
    if not provider.requires_api_key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Provider '{provider.name}' does not require an API key.",
        )
    try:
        created = await insert_provider_key_by_provider_id(
            session=session,
            provider_id=provider.id,
            api_key=key.api_key,
            expiry_days=key.expiry_days,
            created_by=admin.id,
        )
    except ProviderNotFoundError:
        # Deleted by another request since the check above.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Provider {key.provider_id} does not exist.",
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
