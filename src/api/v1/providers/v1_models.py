from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi_cache.decorator import cache
from sqlalchemy.ext.asyncio import AsyncSession

from auth.user import authenticate_user
from core.cache import PROVIDERS_CACHE_NAMESPACE, cache_key_builder
from core.logging import get_logger
from database.model_sampling import select_model_sampling_values_by_model_uuid
from database.provider_models import (
    ProviderModelNotFoundError,
    select_provider_model_uuid_by_model_id,
)
from database.provider_records import ProviderNotFoundError
from database.session import get_db_session
from database.user import UserIdentity
from providers.models import get_all_models

from .models import ModelSamplingParameters, ModelSamplingRead, ProviderModelsRead

log = get_logger()


router = APIRouter()


@router.get(
    "/providers/models",
    tags=["Providers"],
    response_model=ProviderModelsRead,
    description="Returns a list of available models, divided by Provider and model expertise.",
)
@cache(expire=1800, key_builder=cache_key_builder, namespace=PROVIDERS_CACHE_NAMESPACE)
async def get_models(
    request: Request,
    response: Response,
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> ProviderModelsRead:
    pm = await get_all_models(session=session)
    if not pm:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No models available",
        )
    return ProviderModelsRead(providers=pm)


@router.get(
    "/providers/models/sampling",
    tags=["Providers"],
    description="Returns a dictionary of support model sampling settings.",
    response_model=ModelSamplingRead,
)
@cache(expire=1800, key_builder=cache_key_builder, namespace=PROVIDERS_CACHE_NAMESPACE)
async def get_model_sampling(
    request: Request,
    response: Response,
    provider_name: str,
    model_name: str,
    session: AsyncSession = Depends(get_db_session),
) -> ModelSamplingRead:
    try:
        model_uuid: UUID = await select_provider_model_uuid_by_model_id(
            session=session, provider_name=provider_name, model_id=model_name
        )
    except (ProviderNotFoundError, ProviderModelNotFoundError) as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    sampling = await select_model_sampling_values_by_model_uuid(
        session=session, model_uuid=model_uuid
    )
    return ModelSamplingRead(
        provider=provider_name,
        model=model_name,
        sampling=ModelSamplingParameters(**sampling),
    )
