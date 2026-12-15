from datetime import datetime
from decimal import Decimal
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from core.model_types import ModelType

ModelIdField = Annotated[
    str,
    Field(
        min_length=1,
        max_length=255,
        description="ID of the Model, as used by its Provider's API (e.g. 'claude-opus-5-5').",
    ),
]

ModelNameField = Annotated[
    str,
    Field(
        min_length=1,
        max_length=255,
        description="Human friendly name of the Model (e.g. 'Claude Opus 5.5').",
    ),
]


class ProviderModelPricing(BaseModel):
    """Pricing details of a model"""

    currency_code: Annotated[
        Literal["EUR", "USD"],
        Field(description="Currency code for pricing.", default="USD"),
    ]
    ppm_input_tokens: Annotated[
        Decimal | None,
        Field(description="Price per million input tokens, or null if not priced."),
    ] = None
    ppm_cache_read_tokens: Annotated[
        Decimal | None,
        Field(
            description="Price per million cache read tokens, or null if not priced."
        ),
    ] = None
    ppm_output_token: Annotated[
        Decimal | None,
        Field(description="Price per million output tokens, or null if not priced."),
    ] = None


class ProviderModelBase(BaseModel):
    provider_id: Annotated[
        UUID, Field(description="ID of the Provider that serves the Model.")
    ]
    expertise: Annotated[ModelType, Field(description="Expertise of the Model.")]
    model_id: ModelIdField
    name: ModelNameField
    is_active: Annotated[
        bool,
        Field(description="Whether the Model may be used with this Provider."),
    ] = True


class ProviderModelCreate(ProviderModelBase):
    pricing: Annotated[
        ProviderModelPricing,
        Field(description="Pricing details to set for the Model right away."),
    ]


class ProviderModelUpdate(BaseModel):
    """Fields to change on a Provider model. Omitted fields are left unchanged."""

    name: ModelNameField | None = None
    expertise: Annotated[
        ModelType | None, Field(description="Expertise of the Model.")
    ] = None
    is_active: Annotated[
        bool | None,
        Field(
            description="Enable (true) or disable (false) the Model on its Provider."
        ),
    ] = None
    pricing: Annotated[
        ProviderModelPricing | None,
        Field(
            description="New pricing details for the Model. Omit to leave unchanged."
        ),
    ] = None


class ProviderModelRead(ProviderModelBase):
    id: Annotated[
        UUID, Field(description="Unique ID of this Provider / Model combination.")
    ]
    provider_name: Annotated[
        str, Field(description="Name of the Provider that serves the Model.")
    ]
    pricing: Annotated[
        ProviderModelPricing | None,
        Field(description="Pricing details of the Model, if set."),
    ] = None
    created_at: Annotated[datetime, Field(description="When the Model was added.")]
    updated_at: Annotated[
        datetime, Field(description="When the Model was last updated.")
    ]


class ProviderModelListRead(BaseModel):
    models: Annotated[
        list[ProviderModelRead], Field(description="List of Provider models.")
    ]
