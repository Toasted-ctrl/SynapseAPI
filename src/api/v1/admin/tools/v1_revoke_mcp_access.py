from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import authorize_admin
from database.mcp_access import MCPAccessNotFoundError, delete_mcp_access_by_user_id
from database.session import get_db_session

router = APIRouter()


@router.delete(
    "/admin/tools/mcp-access",
    tags=["Admin / MCP Access"],
    description="Revokes a User's access to an MCP server. Requires Admin permissions.",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "Access record does not exist."}
    },
    dependencies=[Depends(authorize_admin)],
)
async def admin_revoke_mcp_access(
    user_id: UUID,
    mcp_id: UUID,
    session: AsyncSession = Depends(get_db_session),
) -> None:
    try:
        await delete_mcp_access_by_user_id(
            user_id=user_id, mcp_id=mcp_id, session=session
        )
    except MCPAccessNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
