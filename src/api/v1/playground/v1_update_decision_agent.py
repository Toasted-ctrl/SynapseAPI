from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.user import authenticate_user
from database.agent import (
    AgentNameConflictError,
    AgentNotFoundError,
    update_decision_agent_configuration,
)
from database.session import get_db_session
from database.user import UserIdentity

from .models import DecisionAgentConfigurationCreate, DecisionAgentConfigurationRead

router = APIRouter()


@router.put(
    "/playground/decision-agent",
    tags=["Playground / Decision Agent"],
    description="Updates the configuration of a Decision Agent.",
    response_model=DecisionAgentConfigurationRead,
)
async def update_decision_agent(
    payload: DecisionAgentConfigurationCreate,
    agent_id: UUID,
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> DecisionAgentConfigurationRead:
    try:
        return await update_decision_agent_configuration(
            session=session, user_id=user.user_id, agent_id=agent_id, config=payload
        )
    except AgentNameConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Unable to update decision agent '{agent_id}': {e!s}",
        )
    except AgentNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unable to update decision agent '{agent_id}': {e!s}",
        )
