from fastapi import APIRouter, Depends
from fastapi_cache.decorator import cache
from sqlalchemy.ext.asyncio import AsyncSession

from auth.user import authenticate_user
from core.cache import PROVIDERS_CACHE_NAMESPACE, cache_key_builder
from database.provider_configurations import select_all_provider_configurations
from database.session import get_db_session
from database.user import UserIdentity

from .models import ProviderRead, ProvidersRead

router = APIRouter()


@router.get(
    "/providers/configuration",
    response_model=ProvidersRead,
    description=(
        "Returns a list of Providers that are available through the API. "
        "Indicates whether a Provider requires an API key, "
        "and if an unexpired Provider API key has been configured."
    ),
    tags=["Providers"],
)
@cache(expire=600, key_builder=cache_key_builder, namespace=PROVIDERS_CACHE_NAMESPACE)
async def get_all_providers(
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> ProvidersRead:
    p_reg = await select_all_provider_configurations(session=session)
    return ProvidersRead(providers=[ProviderRead.model_validate(p) for p in p_reg])
