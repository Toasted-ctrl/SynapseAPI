from decimal import Decimal
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, Field


class TranscriptionAccessUpdate(BaseModel):
    has_access: Annotated[
        bool,
        Field(description="True to enable transcription access, False to disable it."),
    ]


class TranscriptionAccessRead(BaseModel):
    has_access: Annotated[
        bool, Field(description="Whether the User currently has transcription access.")
    ]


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
    spend_limit_usd: Annotated[
        Decimal, Field(description="Maximum allowed spend in USD.")
    ]
    has_limit: Annotated[
        bool, Field(description="Whether the spend limit is enforced for the User.")
    ]


class UserPrivilegesUpdate(BaseModel):
    """Privileges to change for a User. Omitted privileges are left unchanged, and a
    privilege the User has no record for yet is created."""

    transcription: Annotated[
        TranscriptionAccessUpdate | None,
        Field(description="Transcription access to set for the User."),
    ] = None
    spend_limit: Annotated[
        UserSpendLimitUpdate | None,
        Field(description="Spend limit fields to change for the User."),
    ] = None


class UserPrivilegesRead(BaseModel):
    """A User's privileges. A privilege the User has no record for is shown with its
    default: no transcription access, and a spend limit of $0 that is enforced."""

    user_id: Annotated[UUID, Field(description="ID of the User.")]
    transcription: Annotated[
        TranscriptionAccessRead,
        Field(description="The User's access to the transcription functions."),
    ]
    spend_limit: Annotated[
        UserSpendLimitRead, Field(description="The User's spend limit.")
    ]
