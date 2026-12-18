from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

MCPName = Annotated[str, Field(description="Name of the MCP.")]

MCPTransport = Annotated[
    Literal["streamable_http"],
    Field(
        description="Transport Type of the MCP. Currently only streamable_http is supported."
    ),
]

MCPUrl = Annotated[str, Field(description="URL of the MCP.")]

MCPIsActive = Annotated[
    bool,
    Field(
        description="Whether the MCP may be used. Disabled MCPs are hidden from "
        "Users and skipped by agents that use them."
    ),
]


class MCPConfigurationBase(BaseModel):
    name: MCPName
    transport: MCPTransport = "streamable_http"
    url: MCPUrl
    is_active: MCPIsActive = True


class MCPConfigurationRead(MCPConfigurationBase):
    id: Annotated[UUID, Field(description="ID of the MCP.")]


class MCPConfigurationListRead(BaseModel):
    mcps: list[MCPConfigurationRead]


class MCPConfigurationCreate(MCPConfigurationBase):
    pass


class MCPConfigurationUpdate(BaseModel):
    """Fields to change on an MCP. Omitted fields are left unchanged."""

    name: MCPName | None = None
    transport: MCPTransport | None = None
    url: MCPUrl | None = None
    is_active: MCPIsActive | None = None


class MCPAccessGrantCreate(BaseModel):
    user_id: Annotated[UUID, Field(description="ID of the User to grant access to.")]
    mcp_id: Annotated[
        UUID, Field(description="ID of the MCP the User gains access to.")
    ]


class MCPAccessRead(BaseModel):
    user_id: Annotated[UUID, Field(description="ID of the User.")]
    mcp_id: Annotated[UUID, Field(description="ID of the MCP the User has access to.")]


class MCPAccessUserListRead(BaseModel):
    user_ids: Annotated[
        list[UUID],
        Field(description="IDs of the Users that have access to the MCP."),
    ]
