from dataclasses import asdict
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from database.mcp_servers import (
    MCPNameConflictError,
    MCPNotFoundError,
    MCPServerRecord,
    delete_mcp_by_id,
    insert_mcp_record,
    select_mcp_records,
    update_mcp_record,
)
from database.session import get_db_session

from .models import (
    MCPConfigurationCreate,
    MCPConfigurationListRead,
    MCPConfigurationRead,
    MCPConfigurationUpdate,
)

router = APIRouter()


@router.get(
    "/admin/tools/mcp",
    tags=["Admin / Tools"],
    description="Lists all MCPs with their configuration, including disabled ones. "
    "Requires Admin permissions.",
    response_model=MCPConfigurationListRead,
    dependencies=[Depends(authorize_admin)],
)
async def admin_get_tools_mcps(
    session: AsyncSession = Depends(get_db_session),
) -> MCPConfigurationListRead:
    mcps = await select_mcp_records(session=session)
    return MCPConfigurationListRead(
        mcps=[MCPConfigurationRead(**asdict(mcp)) for mcp in mcps]
    )


@router.post(
    "/admin/tools/mcp",
    tags=["Admin / Tools"],
    description="Adds a new MCP tool to the database. Requires Admin permissions.",
    response_model=MCPConfigurationRead,
    responses={
        status.HTTP_409_CONFLICT: {
            "description": "An MCP with this name already exists."
        }
    },
)
async def admin_add_tools_mcp(
    payload: MCPConfigurationCreate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> MCPConfigurationRead:
    try:
        mcp = await insert_mcp_record(
            session=session,
            mcp_config=MCPServerRecord(**payload.model_dump()),
            created_by=admin.id,
        )
    except MCPNameConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    return MCPConfigurationRead(**asdict(mcp))


@router.patch(
    "/admin/tools/mcp/{mcp_id}",
    tags=["Admin / Tools"],
    description="Updates an MCP. Omitted fields are left unchanged. "
    "Requires Admin permissions.",
    response_model=MCPConfigurationRead,
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "MCP does not exist."},
        status.HTTP_409_CONFLICT: {"description": "Another MCP already has this name."},
    },
)
async def admin_update_tools_mcp(
    mcp_id: UUID,
    update: MCPConfigurationUpdate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> MCPConfigurationRead:
    try:
        mcp = await update_mcp_record(
            session=session,
            mcp_id=mcp_id,
            name=update.name,
            url=update.url,
            transport=update.transport,
            is_active=update.is_active,
            updated_by=admin.id,
        )
    except MCPNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    except MCPNameConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    return MCPConfigurationRead(**asdict(mcp))


@router.delete(
    "/admin/tools/mcp",
    tags=["Admin / Tools"],
    description="Deletes an MCP from the database. Requires Admin permissions.",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(authorize_admin)],
)
async def admin_delete_mcp(
    mcp_id: UUID,
    session: AsyncSession = Depends(get_db_session),
) -> None:
    try:
        await delete_mcp_by_id(session=session, mcp_id=mcp_id)
    except MCPNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
