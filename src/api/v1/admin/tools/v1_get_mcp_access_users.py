from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from database.mcp_access import select_mcp_users_access_by_mcp_id
from database.mcp_servers import MCPNotFoundError, select_mcp_record_by_mcp_id
from database.session import get_db_session

from .models import MCPAccessUserListRead

router = APIRouter()


@router.get(
    "/admin/tools/mcp-access/{mcp_id}",
    tags=["Admin / MCP Access"],
    description="Lists the Users that have access to an MCP. Requires Admin permissions.",
    response_model=MCPAccessUserListRead,
    responses={status.HTTP_404_NOT_FOUND: {"description": "MCP does not exist."}},
    dependencies=[Depends(authorize_admin)],
)
async def admin_get_mcp_access_users(
    mcp_id: UUID,
    session: AsyncSession = Depends(get_db_session),
) -> MCPAccessUserListRead:
    try:
        await select_mcp_record_by_mcp_id(session=session, mcp_id=mcp_id)
    except MCPNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    user_ids = await select_mcp_users_access_by_mcp_id(mcp_id=mcp_id, session=session)
    return MCPAccessUserListRead(user_ids=user_ids)
