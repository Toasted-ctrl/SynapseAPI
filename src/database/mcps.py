from dataclasses import asdict, dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .schemas.mcp import MCPsT

log = get_logger()


@dataclass(frozen=True)
class MCP:
    """Minimal MCP representation with ID and name only.

    Attributes:
        id: The UUID identifier of the MCP.
        name: The name of the MCP.
    """

    id: UUID
    name: str


async def get_mcps(session: AsyncSession) -> list[MCP]:
    """Returns a list of all available MCPs.

    Args:
        session: Async SQLAlchemy session.

    Returns:
        List of MCP objects with ID and name only.
    """
    mcps = (await session.scalars(select(MCPsT))).all()
    log.debug(f"Found {len(mcps)} MCP configurations.")
    return [MCP(id=mcp.id, name=mcp.name) for mcp in mcps]


class MCPNotFoundError(ValueError):
    """Raised when an MCP could not be found in the database."""

    pass


class MCPNameConflictError(ValueError):
    """Raised when attempting to insert an MCP with a name that already exists."""

    pass


@dataclass(frozen=True)
class MCPRecord:
    """Represents an MCP configuration with optional ID.

    Attributes:
        name: The name of the MCP.
        url: The URL endpoint of the MCP server.
        transport: The transport protocol (e.g., 'streamable_http', 'sse', 'websocket').
        id: Optional UUID identifier, assigned on insertion if not provided.
    """

    name: str
    url: str
    transport: str
    id: UUID | None = None


async def get_mcp_by_id(session: AsyncSession, mcp_id: UUID) -> MCPRecord:
    """Returns MCP configuration based on MCP id.

    Args:
        session: Async SQLAlchemy session.
        mcp_id: The UUID of the MCP to fetch.

    Returns:
        MCPRecord with the configuration details.

    Raises:
        MCPNotFoundError: If no MCP with the given ID exists.
    """
    mcp = (
        await session.execute(select(MCPsT).where(MCPsT.id == mcp_id))
    ).scalar_one_or_none()
    if not mcp:
        raise MCPNotFoundError(f"MCP with ID {mcp_id} does not exist.")
    log.debug(f"Fetched configuration details for MCP '{mcp_id}'")
    return MCPRecord(id=mcp.id, name=mcp.name, url=mcp.url, transport=mcp.transport)


async def insert_mcp_record(session: AsyncSession, mcp_config: MCPRecord) -> MCPRecord:
    """Inserts a new MCP configuration into the database.

    Args:
        session: Async SQLAlchemy session.
        mcp_config: The MCP configuration to insert.

    Returns:
        The inserted MCPRecord with generated ID.

    Raises:
        MCPNameConflictError: If an MCP with the same name already exists.
    """
    exists = (
        await session.execute(select(MCPsT).where(MCPsT.name == mcp_config.name))
    ).scalar_one_or_none()
    if exists:
        raise MCPNameConflictError(f"MCP with name '{mcp_config.name}' already exists")
    mcp = MCPsT(**asdict(mcp_config))
    session.add(mcp)
    await session.flush()
    log.info(f"Inserted MCP {mcp.name}")
    return MCPRecord(id=mcp.id, name=mcp.name, url=mcp.url, transport=mcp.transport)


async def delete_mcp_by_id(session: AsyncSession, mcp_id: UUID) -> None:
    """Deletes an MCP from the database by its ID.

    Args:
        session: Async SQLAlchemy session.
        mcp_id: The UUID of the MCP to delete.

    Raises:
        MCPNotFoundError: If no MCP with the given ID exists.
    """
    mcp = (
        await session.execute(select(MCPsT).where(MCPsT.id == mcp_id))
    ).scalar_one_or_none()
    if not mcp:
        log.debug(f"MCP with ID {mcp_id} does not exist")
        raise MCPNotFoundError(f"MCP with ID {mcp_id} does not exist.")
    await session.delete(mcp)
    log.debug(f"Deleted MCP {mcp_id}")
