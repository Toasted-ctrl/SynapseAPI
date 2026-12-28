from datetime import datetime
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, Field

# Shared by ProviderKeyCreate and ProviderKeyUpdate, so both validate the same way.
ApiKey = Annotated[
    str,
    Field(
        min_length=10,
        max_length=300,
        description="The plaintext API key. Stored encrypted.",
    ),
]
ExpiryDays = Annotated[
    int,
    Field(ge=1, le=365, description="Days until the API key expires."),
]


class ProviderKeyCreate(BaseModel):
    """Request model for adding an API key to a Provider."""

    provider_id: Annotated[
        UUID,
        Field(description="ID of the Provider to add the API key to."),
    ]
    api_key: ApiKey
    expiry_days: ExpiryDays = 30


class ProviderKeyUpdate(BaseModel):
    """Request model for replacing a Provider's API key. The Provider is given
    in the path."""

    api_key: ApiKey
    expiry_days: ExpiryDays = 30


class ProviderKeyRead(BaseModel):
    """Response model for a newly added or replacement Provider API key."""

    provider_id: Annotated[UUID, Field(description="ID of the Provider.")]
    provider_name: Annotated[str, Field(description="Name of the Provider.")]
    api_key_short: Annotated[
        str, Field(description="First 10 characters of the API key.")
    ]
    expires_at: Annotated[
        datetime, Field(description="When the API key expires (UTC).")
    ]
    created_at: Annotated[
        datetime, Field(description="When the API key was added (UTC).")
    ]


class ProviderKeyStatusRead(BaseModel):
    """Response model for the API key status of a single Provider."""

    provider_id: Annotated[UUID, Field(description="ID of the Provider.")]
    provider_name: Annotated[str, Field(description="Name of the Provider.")]
    requires_api_key: Annotated[
        bool, Field(description="Whether the Provider requires an API key.")
    ]
    api_key_configured: Annotated[
        bool,
        Field(
            description="True if the Provider requires an API key and has an "
            "unexpired one."
        ),
    ]
    api_key_id: Annotated[
        UUID | None,
        Field(description="ID of the unexpired API key, if any."),
    ] = None
    api_key_short: Annotated[
        str | None,
        Field(description="First 10 characters of the unexpired API key, if any."),
    ] = None
    expires_at: Annotated[
        datetime | None,
        Field(description="When the unexpired API key expires (UTC), if any."),
    ] = None


class ProviderKeyStatusListRead(BaseModel):
    """Response model for the API key status of every Provider."""

    providers: Annotated[
        list[ProviderKeyStatusRead],
        Field(description="API key status of every Provider."),
    ]


class ProviderKeyDeactivationBase(BaseModel):
    """Fields shared by the deactivation request and response."""

    provider_id: Annotated[
        UUID,
        Field(description="ID of the Provider whose API keys to deactivate."),
    ]


class ProviderKeyDeactivationCreate(ProviderKeyDeactivationBase):
    """Request model for deactivating a Provider's API keys."""


class ProviderKeyDeactivationRead(ProviderKeyDeactivationBase):
    """Response model for a deactivation of a Provider's API keys."""

    provider_name: Annotated[str, Field(description="Name of the Provider.")]
    deactivated_count: Annotated[
        int, Field(description="How many unexpired API keys were deactivated.")
    ]
    deactivated_at: Annotated[
        datetime, Field(description="When the API keys stopped working (UTC).")
    ]
