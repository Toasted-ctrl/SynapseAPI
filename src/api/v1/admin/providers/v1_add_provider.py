from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from core.cache import clear_providers_cache
from database.provider_records import ProviderConflictError, insert_provider_record
from database.session import get_db_session

from .models import ProviderCreate, ProviderRead

router = APIRouter()


@router.post(
    "/admin/providers",
    tags=["Admin / Providers"],
    description="Register a new provider. Requires Admin permissions.",
    response_model=ProviderRead,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(authorize_admin)],
)
async def admin_add_provider(
    payload: ProviderCreate,
    session: AsyncSession = Depends(get_db_session),
) -> ProviderRead:
    """Add a new provider to the database.

    This endpoint creates a new provider record in the database. A provider whose
    name, base_url or mac_address is already in use is rejected.

    Args:
        provider: The provider data to create.
        session: The async SQLAlchemy session.

    Returns:
        ProviderRead: The newly created provider record.

    Raises:
        HTTPException 409: If a provider with the same attributes already exists.
    """
    try:
        created = await insert_provider_record(
            name=payload.name,
            base_url=payload.base_url,
            internal=payload.internal,
            requires_api_key=payload.requires_api_key,
            langchain_con=payload.langchain_con,
            use_responses_api=payload.use_responses_api,
            is_active=payload.is_active,
            session=session,
            mac_address=payload.mac_address,
            host=payload.host,
        )
    except ProviderConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    await clear_providers_cache()
    return ProviderRead(**asdict(created))
