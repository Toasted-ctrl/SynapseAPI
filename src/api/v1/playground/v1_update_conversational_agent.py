from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.user import authenticate_user
from database.agent import (
    AgentNameConflictError,
    AgentNotFoundError,
    AgentReferenceError,
    update_agent_configuration,
)
from database.session import get_db_session
from database.user import UserIdentity

from .models import AgentConfigurationCreate, AgentConfigurationRead

router = APIRouter()


@router.put(
    "/playground/conversational-agent",
    tags=["Playground / Conversational Agent"],
    description="Updates the configuration of a Conversational Agent.",
    response_model=AgentConfigurationRead,
)
async def update_conversational_agent(
    payload: AgentConfigurationCreate,
    agent_id: UUID,
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> AgentConfigurationRead:
    try:
        return await update_agent_configuration(
            session=session, user_id=user.user_id, agent_id=agent_id, config=payload
        )
    except AgentNameConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Unable to update agent '{agent_id}': {e!s}",
        )
    except AgentNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unable to update agent '{agent_id}': {e!s}",
        )
    except AgentReferenceError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Unable to update agent '{agent_id}': {e!s}",
        )
