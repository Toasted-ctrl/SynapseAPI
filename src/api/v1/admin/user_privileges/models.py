from decimal import Decimal
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, Field


class TranscriptionAccessGrantCreate(BaseModel):
    user_id: Annotated[
        UUID, Field(description="ID of the User to grant transcription access to.")
    ]


class TranscriptionAccessUpdateCreate(BaseModel):
    user_id: Annotated[
        UUID, Field(description="ID of the User whose transcription access changes.")
    ]
    has_access: Annotated[
        bool,
        Field(description="True to enable transcription access, False to disable it."),
    ]


class TranscriptionAccessRead(BaseModel):
    user_id: Annotated[UUID, Field(description="ID of the User.")]
    has_access: Annotated[
        bool, Field(description="Whether the User currently has transcription access.")
    ]


class UserSpendLimitCreate(BaseModel):
    spend_limit_usd: Annotated[
        Decimal,
        Field(ge=0, description="Maximum allowed spend in USD."),
    ]
    has_limit: Annotated[
        bool, Field(description="Whether the spend limit is enforced for the User.")
    ] = True


class UserSpendLimitUpdate(BaseModel):
    """Fields to change on a User's spend limit. Omitted fields are left unchanged."""

    spend_limit_usd: Annotated[
        Decimal | None,
        Field(ge=0, description="Maximum allowed spend in USD."),
    ] = None
    has_limit: Annotated[
        bool | None,
        Field(description="Whether the spend limit is enforced for the User."),
    ] = None


class UserSpendLimitRead(BaseModel):
    user_id: Annotated[UUID, Field(description="ID of the User.")]
    spend_limit_usd: Annotated[
        Decimal, Field(description="Maximum allowed spend in USD.")
    ]
    has_limit: Annotated[
        bool, Field(description="Whether the spend limit is enforced for the User.")
    ]
