from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from database.provider_configurations import select_all_provider_configurations
from database.session import get_db_session

from .models import ProviderKeyStatusListRead, ProviderKeyStatusRead

router = APIRouter()


@router.get(
    "/admin/provider-keys",
    tags=["Admin / Provider Keys"],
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
