from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.admin import UserAdminRecord, authorize_admin
from database.administrators import NoAdminError, select_user_admin_record_by_user_id
from database.mcp_access import MCPAccessConflictError, insert_mcp_access_by_user_id
from database.mcp_servers import MCPNotFoundError, select_mcp_record_by_mcp_id
from database.session import get_db_session
from database.user import UserNotFoundError, select_user_person_record_by_user_id

from .models import MCPAccessGrantCreate, MCPAccessRead

router = APIRouter()


@router.post(
    "/admin/tools/mcp-access",
    tags=["Admin / MCP Access"],
    description="Grants a User access to an MCP server. Requires Admin permissions.",
    response_model=MCPAccessRead,
    status_code=status.HTTP_201_CREATED,
    responses={
        status.HTTP_404_NOT_FOUND: {"description": "User or MCP does not exist."},
        status.HTTP_409_CONFLICT: {
            "description": "The User already has an access record for this MCP."
        },
    },
)
async def admin_grant_mcp_access(
    payload: MCPAccessGrantCreate,
    session: AsyncSession = Depends(get_db_session),
    admin: UserAdminRecord = Depends(authorize_admin),
) -> MCPAccessRead:
    try:
        await select_user_person_record_by_user_id(
            session=session, user_id=payload.user_id
        )
    except UserNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    try:
        await select_mcp_record_by_mcp_id(session=session, mcp_id=payload.mcp_id)
    except MCPNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
    try:
        await select_user_admin_record_by_user_id(
            user_id=payload.user_id, session=session
        )
    except NoAdminError:
        pass
    else:
        # Admins have access to all MCPs by default; no access record needed.
        return MCPAccessRead(user_id=payload.user_id, mcp_id=payload.mcp_id)
    try:
        access = await insert_mcp_access_by_user_id(
            user_id=payload.user_id,
            mcp_id=payload.mcp_id,
            session=session,
            created_by=admin.id,
        )
    except MCPAccessConflictError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e))
    return MCPAccessRead(**asdict(access))
