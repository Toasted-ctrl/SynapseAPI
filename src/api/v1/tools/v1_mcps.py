from dataclasses import asdict

from fastapi import APIRouter, Depends
from fastapi_cache.decorator import cache
from sqlalchemy.ext.asyncio import AsyncSession

from auth.user import authenticate_user
from core.cache import cache_key_builder
from database.mcp_access import select_active_mcp_servers_by_user_id
from database.session import get_db_session
from database.user import UserIdentity

from .models import McpsRead

router = APIRouter()


@router.get(
    "/tools/mcp",
    tags=["Tools"],
    description="Retrieves the active MCP servers the authenticated User has access to. Admins have access to all active MCPs.",
    response_model=McpsRead,
)
@cache(expire=300, key_builder=cache_key_builder)
async def get_tools_mcp(
    session: AsyncSession = Depends(get_db_session),
    user: UserIdentity = Depends(authenticate_user),
) -> McpsRead:
    mcps = await select_active_mcp_servers_by_user_id(
        user_id=user.user_id, session=session
    )
    return McpsRead(mcps=[asdict(mcp) for mcp in mcps])
