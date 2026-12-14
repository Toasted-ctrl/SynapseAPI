from decimal import Decimal
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, Field

from database.client import ClientType


class AdminUserRead(BaseModel):
    user_id: Annotated[UUID, Field(description="ID of the User.")]
    client_id: Annotated[
        UUID, Field(description="ID of the Client the User belongs to.")
    ]
    client_type: Annotated[
        ClientType,
        Field(
            description="Type of the Client the User belongs to (web_app, user_cli or service_account)."
        ),
    ]
    client_name: Annotated[
        str, Field(description="Name of the Client the User belongs to.")
    ]


class AdminUserListRead(BaseModel):
    users: Annotated[
        list[AdminUserRead],
        Field(description="Users registered with the looked-up email address."),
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
