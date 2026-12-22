from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from core.cache import clear_providers_cache
from core.model_types import model_config
from database.provider_model_pricing import (
    ModelPricingNotFoundError,
    select_model_pricing_by_model_uuid,
    update_model_pricing_by_model_uuid,
)
from database.provider_models import ProviderModelNotFoundError, update_provider_model
from database.session import get_db_session

from .models import ProviderModelPricing, ProviderModelRead, ProviderModelUpdate

router = APIRouter()


@router.patch(
    "/admin/models/{id}",
    tags=["Admin / Models"],
    description="Update a Provider model, e.g. enable or disable it with 'is_active'. "
    "Requires Admin permissions.",
    response_model=ProviderModelRead,
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Provider model does not exist."}
    },
)
async def admin_update_model(
    id: UUID,
    update: ProviderModelUpdate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> ProviderModelRead:
    try:
        updated = await update_provider_model(
            session=session,
            id=id,
            updated_by=admin.id,
            name=update.name,
            expertise=update.expertise,
            is_active=update.is_active,
        )
    except ProviderModelNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    pricing: ProviderModelPricing | None = None
    if update.pricing is not None:
        p = await update_model_pricing_by_model_uuid(
            model_uuid=updated.id,
            session=session,
            currency_code=update.pricing.currency_code,
            updated_by=admin.id,
            input_m_tok=update.pricing.ppm_input_tokens,
            cache_read_m_tok=update.pricing.ppm_cache_read_tokens,
            output_m_tok=update.pricing.ppm_output_token,
        )
        pricing = ProviderModelPricing(
            currency_code=p.currency_code,
            ppm_input_tokens=p.input_m_tok,
            ppm_cache_read_tokens=p.cache_read_m_tok,
            ppm_output_token=p.output_m_tok,
        )
    else:
        try:
            p = await select_model_pricing_by_model_uuid(
                session=session, model_uuid=updated.id
            )
            pricing = ProviderModelPricing(
                currency_code=p.currency_code,
                ppm_input_tokens=p.input_m_tok,
                ppm_cache_read_tokens=p.cache_read_m_tok,
                ppm_output_token=p.output_m_tok,
            )
        except ModelPricingNotFoundError:
            pricing = None
    await clear_providers_cache()
    model_config.invalidate(updated.provider_name)
    return ProviderModelRead(**asdict(updated), pricing=pricing)
