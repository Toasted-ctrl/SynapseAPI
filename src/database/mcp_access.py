from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .administrators import NoAdminError, select_user_admin_record_by_user_id
from .schemas.mcp_access import MCPAccessSchema
from .schemas.mcp_servers import MCPServerSchema

log = get_logger()


class MCPError(Exception):
    """Base exception for MCP operations."""


class MCPAccessConflictError(MCPError):
    """The requested access record already exists."""

    def __init__(self, user_id: UUID, mcp_id: UUID):
        self.user_id = user_id
        self.mcp_id = mcp_id
        super().__init__(
            f"Access for User {self.user_id} to MCP {self.mcp_id} already exists"
        )


class MCPAccessNotFoundError(MCPError):
    """The requested access record does not exist."""

    def __init__(self, user_id: UUID, mcp_id: UUID):
        self.user_id = user_id
        self.mcp_id = mcp_id
        super().__init__(
            f"Access for User {self.user_id} to MCP {self.mcp_id} does not exist"
        )


MCP_ACCESS_PK = "mcp_access_pkey"


def _is_mcp_access_duplicate(exc: IntegrityError) -> bool:
    """Whether the IntegrityError is a duplicate on the mcp_access primary key.

    Matches Postgres SQLSTATE 23505 (unique_violation) where the violated
    constraint is the table's primary key, distinguishing a duplicate
    (user_id, mcp_id) pair from any other unique or integrity violation.
    The constraint name is read from the driver's error: asyncpg exposes it
    as a direct attribute, psycopg via diag.
    """
    original = getattr(exc, "orig", None)
    if original is None:
        return False
    sqlstate = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
    if sqlstate != "23505":
        return False
    diag = getattr(original, "diag", None)
    constraint = getattr(diag, "constraint_name", None) or getattr(
        original, "constraint_name", None
    )
    return constraint == MCP_ACCESS_PK


@dataclass(frozen=True)
class UserMCPAccessRecord:
    user_id: UUID
    mcp_id: UUID


@dataclass(frozen=True)
class ActiveMCPServer:
    """An active MCP server a User may access, with ID and name only.

    Attributes:
        id: The UUID identifier of the MCP server.
        name: The name of the MCP server.
    """

    id: UUID
    name: str


async def insert_mcp_access_by_user_id(
    user_id: UUID, mcp_id: UUID, session: AsyncSession, created_by: UUID | None = None
) -> UserMCPAccessRecord:
    """Grants a User access to an MCP server.

    Inserts a new row into the mcp_access table; the row's presence grants
    access. The row is only flushed, not committed; the caller owns the
    transaction.

    Args:
        user_id: The ID of the User being granted access.
        mcp_id: The ID of the MCP server the User gains access to.
        session: The async database session.
        created_by: The ID of the administrator performing the grant, or None
            for system-initiated changes. Stored in both created_by and
            updated_by.

    Returns:
        A UserMCPAccessRecord describing the granted access.

    Raises:
        MCPAccessConflictError: If an access record for this (user_id, mcp_id)
            pair already exists.
        IntegrityError: Any other integrity violation (e.g. a foreign key
            violation), re-raised unchanged.
    """
    a = MCPAccessSchema(
        user_id=user_id, mcp_id=mcp_id, created_by=created_by, updated_by=created_by
    )
    session.add(a)
    try:
        await session.flush()
    except IntegrityError as e:
        if _is_mcp_access_duplicate(e):
            raise MCPAccessConflictError(user_id=user_id, mcp_id=mcp_id) from e
        raise
    return UserMCPAccessRecord(user_id=user_id, mcp_id=mcp_id)


async def select_mcp_users_access_by_mcp_id(
    mcp_id: UUID, session: AsyncSession
) -> list[UUID]:
    """Returns the IDs of all Users that have an access record for the given MCP.

    Args:
        mcp_id: The ID of the MCP server.
        session: The async database session.

    Returns:
        The user IDs with an access record for this MCP, or an empty list if
        there are none.
    """
    return list(
        (
            await session.execute(
                select(MCPAccessSchema.user_id).where(MCPAccessSchema.mcp_id == mcp_id)
            )
        )
        .scalars()
        .all()
    )


async def delete_mcp_access_by_user_id(
    user_id: UUID, mcp_id: UUID, session: AsyncSession
) -> UserMCPAccessRecord:
    """Revokes a User's access to an MCP server.

    Deletes the row from the mcp_access table. The delete is only flushed,
    not committed; the caller owns the transaction.

    Args:
        user_id: The ID of the User whose access is revoked.
        mcp_id: The ID of the MCP server the User loses access to.
        session: The async database session.

    Returns:
        A UserMCPAccessRecord identifying the revoked access.

    Raises:
        MCPAccessNotFoundError: If no access record for this (user_id, mcp_id)
            pair exists.
    """
    a = (
        await session.execute(
            select(MCPAccessSchema).where(
                MCPAccessSchema.user_id == user_id,
                MCPAccessSchema.mcp_id == mcp_id,
            )
        )
    ).scalar_one_or_none()
    if a is None:
        raise MCPAccessNotFoundError(user_id=user_id, mcp_id=mcp_id)
    await session.delete(a)
    return UserMCPAccessRecord(user_id=user_id, mcp_id=mcp_id)


async def select_active_mcp_servers_by_user_id(
    user_id: UUID, session: AsyncSession
) -> list[ActiveMCPServer]:
    """Returns the active MCP servers the given User has access to.

    Admin users have access to all active MCPs by default; other Users only
    to the active MCPs they have an access record for in mcp_access. Disabled
    MCPs are always left out.

    Args:
        user_id: The ID of the User.
        session: The async database session.

    Returns:
        The active MCP servers the User may access, or an empty list if there
        are none.
    """
    try:
        await select_user_admin_record_by_user_id(user_id=user_id, session=session)
    except NoAdminError:
        stmt = (
            select(MCPServerSchema)
            .join(MCPAccessSchema, MCPAccessSchema.mcp_id == MCPServerSchema.id)
            .where(MCPAccessSchema.user_id == user_id, MCPServerSchema.is_active)
        )
    else:
        stmt = select(MCPServerSchema).where(MCPServerSchema.is_active)
    mcps = (await session.scalars(stmt)).all()
    log.debug(f"Found {len(mcps)} active MCP server(s) for User {user_id}.")
    return [ActiveMCPServer(id=mcp.id, name=mcp.name) for mcp in mcps]
