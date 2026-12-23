from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from database.provider_records import NoProvidersFoundError, select_all_provider_records
from database.session import get_db_session

from .models import ProviderListRead, ProviderRead

router = APIRouter()


@router.get(
    "/admin/providers",
    tags=["Admin / Providers"],
    description="Get all providers. Requires Admin permissions.",
    response_model=ProviderListRead,
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "No providers found."},
    },
    dependencies=[Depends(authorize_admin)],
)
async def admin_get_providers(
    session: AsyncSession = Depends(get_db_session),
) -> ProviderListRead:
    try:
        providers = await select_all_provider_records(session=session)
    except NoProvidersFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
    return ProviderListRead(providers=[ProviderRead(**asdict(p)) for p in providers])
