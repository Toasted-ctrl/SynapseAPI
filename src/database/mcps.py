from dataclasses import asdict, dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .audit import set_audit_admin
from .schemas.mcps import MCPSchema

log = get_logger()

# Postgres SQLSTATE for unique_violation. `name` is the only unique column on
# mcp_servers (besides the generated primary key), so this means a name clash.
_UNIQUE_VIOLATION = "23505"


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
    """Returns a list of all active MCPs. Disabled MCPs are left out.

    Args:
        session: Async SQLAlchemy session.

    Returns:
        List of MCP objects with ID and name only.
    """
    mcps = (await session.scalars(select(MCPSchema).where(MCPSchema.is_active))).all()
    log.debug(f"Found {len(mcps)} MCP configurations.")
    return [MCP(id=mcp.id, name=mcp.name) for mcp in mcps]


class MCPNotFoundError(ValueError):
    """Raised when an MCP could not be found in the database."""

    pass


class MCPNameConflictError(ValueError):
    """Raised when an MCP would get a name that another MCP already has."""

    pass


@dataclass(frozen=True)
class MCPRecord:
    """Represents an MCP configuration with optional ID.

    Attributes:
        name: The name of the MCP.
        url: The URL endpoint of the MCP server.
        transport: The transport protocol (e.g., 'streamable_http', 'sse', 'websocket').
        is_active: Whether the MCP may be used. Disabled MCPs are hidden from Users
            and skipped when loading agent tools.
        id: Optional UUID identifier, assigned on insertion if not provided.
    """

    name: str
    url: str
    transport: str
    is_active: bool = True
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
    mcp = await _get_mcp_row(session, mcp_id)
    log.debug(f"Fetched configuration details for MCP '{mcp_id}'")
    return _to_record(mcp)


async def select_mcp_records(session: AsyncSession) -> list[MCPRecord]:
    """Returns the full configuration of all MCPs, including disabled ones, sorted
    by name. For Admins; Users get get_mcps instead.

    Args:
        session: Async SQLAlchemy session.

    Returns:
        MCPRecords of all MCPs.
    """
    mcps = (await session.scalars(select(MCPSchema).order_by(MCPSchema.name))).all()
    log.debug(f"Found {len(mcps)} MCP configurations.")
    return [_to_record(mcp) for mcp in mcps]


async def get_active_mcps_by_ids(
    session: AsyncSession, mcp_ids: list[UUID]
) -> list[MCPRecord]:
    """Returns the active MCPs among the given IDs, in one query.

    IDs of MCPs that do not exist or are disabled are left out, so callers can
    compare the result against `mcp_ids` to find them.

    Args:
        session: Async SQLAlchemy session.
        mcp_ids: The UUIDs of the MCPs to fetch.

    Returns:
        MCPRecords of the active MCPs, in no particular order.
    """
    if not mcp_ids:
        return []
    mcps = (
        await session.scalars(
            select(MCPSchema).where(MCPSchema.id.in_(mcp_ids), MCPSchema.is_active)
        )
    ).all()
    log.debug(f"Found {len(mcps)} active MCP(s) out of {len(mcp_ids)} requested.")
    return [_to_record(mcp) for mcp in mcps]


async def insert_mcp_record(
    session: AsyncSession,
    mcp_config: MCPRecord,
    created_by: UUID | None = None,
) -> MCPRecord:
    """Inserts a new MCP configuration into the database.

    Args:
        session: Async SQLAlchemy session.
        mcp_config: The MCP configuration to insert.
        created_by: ID of the Admin adding the MCP. None when added by the system
            (e.g. init scripts); the database role is recorded either way.

    Returns:
        The inserted MCPRecord with generated ID.

    Raises:
        MCPNameConflictError: If an MCP with the same name already exists.
    """
    await _ensure_name_available(session, mcp_config.name)
    mcp = MCPSchema(**asdict(mcp_config), created_by=created_by, updated_by=created_by)
    session.add(mcp)
    await _flush_or_name_conflict(session, mcp_config.name)
    log.info(f"Inserted MCP {mcp.name}")
    return _to_record(mcp)


async def update_mcp_record(
    session: AsyncSession,
    mcp_id: UUID,
    name: str | None = None,
    url: str | None = None,
    transport: str | None = None,
    is_active: bool | None = None,
    updated_by: UUID | None = None,
) -> MCPRecord:
    """Updates an MCP configuration. Fields left as None are not changed.

    Args:
        session: Async SQLAlchemy session.
        mcp_id: The UUID of the MCP to update.
        name: New name of the MCP.
        url: New URL endpoint of the MCP server.
        transport: New transport protocol.
        is_active: Enable (True) or disable (False) the MCP.
        updated_by: ID of the Admin making the change, None for a system change.
            The database trigger writes it to `updated_by`, along with the
            database role.

    Returns:
        The updated MCPRecord.

    Raises:
        MCPNotFoundError: If no MCP with the given ID exists.
        MCPNameConflictError: If another MCP already has the new name.
    """
    mcp = await _get_mcp_row(session, mcp_id)
    if name is not None and name != mcp.name:
        await _ensure_name_available(session, name)
        mcp.name = name
    if url is not None:
        mcp.url = url
    if transport is not None:
        mcp.transport = transport
    if is_active is not None:
        mcp.is_active = is_active
    await set_audit_admin(session, updated_by)
    await _flush_or_name_conflict(session, mcp.name)
    log.info(f"Updated MCP {mcp_id}")
    return _to_record(mcp)


async def delete_mcp_by_id(session: AsyncSession, mcp_id: UUID) -> None:
    """Deletes an MCP from the database by its ID.

    Args:
        session: Async SQLAlchemy session.
        mcp_id: The UUID of the MCP to delete.

    Raises:
        MCPNotFoundError: If no MCP with the given ID exists.
    """
    mcp = await _get_mcp_row(session, mcp_id)
    await session.delete(mcp)
    log.debug(f"Deleted MCP {mcp_id}")


def _to_record(mcp: MCPSchema) -> MCPRecord:
    return MCPRecord(
        id=mcp.id,
        name=mcp.name,
        url=mcp.url,
        transport=mcp.transport,
        is_active=mcp.is_active,
    )


async def _get_mcp_row(session: AsyncSession, mcp_id: UUID) -> MCPSchema:
    """Raises MCPNotFoundError if no MCP with this ID exists."""
    mcp = (
        await session.execute(select(MCPSchema).where(MCPSchema.id == mcp_id))
    ).scalar_one_or_none()
    if not mcp:
        log.debug(f"MCP with ID {mcp_id} does not exist")
        raise MCPNotFoundError(f"MCP with ID {mcp_id} does not exist.")
    return mcp


async def _ensure_name_available(session: AsyncSession, name: str) -> None:
    """Raises MCPNameConflictError if an MCP with this name already exists."""
    exists = (
        await session.execute(select(MCPSchema).where(MCPSchema.name == name))
    ).scalar_one_or_none()
    if exists:
        raise MCPNameConflictError(f"MCP with name '{name}' already exists")


async def _flush_or_name_conflict(session: AsyncSession, name: str) -> None:
    """Flushes, turning a unique name violation (e.g. from a concurrent request that
    passed _ensure_name_available at the same time) into MCPNameConflictError."""
    try:
        await session.flush()
    except IntegrityError as e:
        if getattr(e.orig, "sqlstate", None) == _UNIQUE_VIOLATION:
            raise MCPNameConflictError(f"MCP with name '{name}' already exists") from e
        raise
