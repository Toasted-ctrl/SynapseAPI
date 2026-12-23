from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from core.model_types import ModelType
from database.provider_model_pricing import select_model_pricing_by_model_uuids
from database.provider_models import select_provider_models
from database.session import get_db_session

from .models import ProviderModelListRead, ProviderModelPricing, ProviderModelRead

router = APIRouter()


@router.get(
    "/admin/models",
    tags=["Admin / Models"],
    description="List the models allowed per Provider, optionally filtered by Provider, "
    "expertise and active state. Requires Admin permissions.",
    response_model=ProviderModelListRead,
    dependencies=[Depends(authorize_admin)],
)
async def admin_get_models(
    provider_id: UUID | None = Query(
        default=None, description="Only return models of this Provider."
    ),
    expertise: ModelType | None = Query(
        default=None, description="Only return models with this expertise."
    ),
    active_only: bool = Query(
        default=False, description="Only return models that are enabled."
    ),
    session: AsyncSession = Depends(get_db_session),
) -> ProviderModelListRead:
    models = await select_provider_models(
        session=session,
        provider_id=provider_id,
        expertise=expertise,
        active_only=active_only,
    )
    pricing_by_uuid = await select_model_pricing_by_model_uuids(
        session=session, model_uuids=[m.id for m in models]
    )
    return ProviderModelListRead(
        models=[
            ProviderModelRead(
                **asdict(m),
                pricing=(
                    ProviderModelPricing(
                        currency_code=p.currency_code,
                        ppm_input_tokens=p.input_m_tok,
                        ppm_cache_read_tokens=p.cache_read_m_tok,
                        ppm_output_token=p.output_m_tok,
                    )
                    if (p := pricing_by_uuid.get(m.id)) is not None
                    else None
                ),
            )
            for m in models
        ]
    )
