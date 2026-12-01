from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi_cache.decorator import cache
from sqlalchemy.ext.asyncio import AsyncSession

from auth.user import authenticate_user
from core.cache import cache_key_builder
from database.mcps import get_mcps
from database.session import get_db_session
from database.user import UserIdentity

from .models import McpsRead

router = APIRouter()


@router.get(
    "/tools/mcp",
    tags=["Tools"],
    description="Retrieves a list of currently configured MCP servers.",
    response_model=McpsRead,
)
@cache(expire=300, key_builder=cache_key_builder)
async def get_tools_mcp(
    session: AsyncSession = Depends(get_db_session),
    user: UserIdentity = Depends(authenticate_user),
) -> McpsRead:
    mcps = await get_mcps(session=session)
    if not mcps:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="No MCP servers found"
        )
    return McpsRead(mcps=[asdict(mcp) for mcp in mcps])
