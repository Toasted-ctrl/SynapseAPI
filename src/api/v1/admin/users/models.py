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
