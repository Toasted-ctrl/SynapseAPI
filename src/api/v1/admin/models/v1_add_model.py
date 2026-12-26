from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from core.cache import clear_providers_cache
from core.model_types import model_config
from database.provider_model_pricing import insert_model_pricing_by_model_uuid
from database.provider_models import ProviderModelConflictError, insert_provider_model
from database.provider_records import ProviderNotFoundError
from database.session import get_db_session

from .models import ProviderModelCreate, ProviderModelRead

router = APIRouter()


@router.post(
    "/admin/models",
    tags=["Admin / Models"],
    description="Allow a model on a Provider. Requires Admin permissions.",
    response_model=ProviderModelRead,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Provider does not exist."},
        status.HTTP_409_CONFLICT: {
            "description": "The Provider already has a model with this model_id."
        },
    },
)
async def admin_add_model(
    model: ProviderModelCreate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> ProviderModelRead:
    try:
        created = await insert_provider_model(
            session=session,
            provider_id=model.provider_id,
            expertise=model.expertise,
            model_id=model.model_id,
            name=model.name,
            is_active=model.is_active,
            created_by=admin.id,
        )
    except ProviderNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except ProviderModelConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    await insert_model_pricing_by_model_uuid(
        model_uuid=created.id,
        session=session,
        currency_code=model.pricing.currency_code,
        created_by=admin.id,
        input_m_tok=model.pricing.ppm_input_tokens,
        cache_read_m_tok=model.pricing.ppm_cache_read_tokens,
        output_m_tok=model.pricing.ppm_output_token,
    )
    await clear_providers_cache()
    model_config.invalidate(created.provider_name)
    return ProviderModelRead(**asdict(created), pricing=model.pricing)
