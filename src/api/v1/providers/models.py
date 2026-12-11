from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class AvailableModelRead(BaseModel):
    model_id: Annotated[
        str,
        Field(
            description="ID of the Model, as used in inference requests (e.g. 'claude-opus-5-5')."
        ),
    ]
    name: Annotated[
        str,
        Field(description="Human friendly name of the Model (e.g. 'Claude Opus 5.5')."),
    ]


class ProviderModelsRead(BaseModel):
    providers: Annotated[
        dict[str, dict[str, list[AvailableModelRead]]],
        Field(description="Available Models per Provider name, divided by expertise."),
    ]


class ModelSamplingParameters(BaseModel):
    temperature: bool = False
    top_k: bool = False
    top_p: bool = False


class ModelSamplingRead(BaseModel):
    provider: str
    model: str
    sampling: ModelSamplingParameters


class ProviderRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    name: str
    internal: bool
    requires_api_key: bool
    api_key_configured: bool | None = None
    api_key_id: UUID | None = None
    api_key_short: str | None = None
    api_key_expiry_date: datetime | None = None


class ProvidersRead(BaseModel):
    providers: list[ProviderRead]
