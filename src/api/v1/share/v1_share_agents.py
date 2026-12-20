from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.user import authenticate_user
from database.agent_ownership import AgentNotFoundOrNotOwnedError
from database.agent_sharing import (
    AgentAlreadySharedError,
    AgentNotSharedWithUserError,
    AgentOwnedByUserError,
    delete_shared_agent_from_user,
    insert_share_agent_with_user_id,
    select_users_agent_access_by_agent_id,
)
from database.session import get_db_session
from database.user import UserIdentity, UserNotFoundError

from .models import GrantAgentAccessRead, UserAgentAccessRead

router = APIRouter()


@router.get(
    "/share/agent",
    tags=["Share"],
    description=(
        "Retrieves User ids which have access to a specific Agent. "
        "Requester must be the owner of the Agent."
    ),
    response_model=UserAgentAccessRead,
)
async def get_agent_shared_users(
    agent_id: UUID,
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> UserAgentAccessRead:
    try:
        users = await select_users_agent_access_by_agent_id(
            owner_user_id=user.user_id, agent_id=agent_id, session=session
        )
        return UserAgentAccessRead(users=users)
    except AgentNotFoundOrNotOwnedError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )


@router.post(
    "/share/agent",
    tags=["Share"],
    description=(
        "Shares an Agent with another User. Requester must be the owner of the Agent."
    ),
    response_model=GrantAgentAccessRead,
)
async def share_agent(
    agent_id: UUID,
    share_with_user_id: UUID,
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> GrantAgentAccessRead:
    try:
        returned_agent_id = await insert_share_agent_with_user_id(
            owner_user_id=user.user_id,
            agent_id=agent_id,
            share_with_user_id=share_with_user_id,
            session=session,
        )
        return GrantAgentAccessRead(id=returned_agent_id)
    except AgentNotFoundOrNotOwnedError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
    except AgentOwnedByUserError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except UserNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
    except AgentAlreadySharedError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(e),
        )


@router.delete(
    "/share/agent",
    tags=["Share"],
    description="Removes access to an Agent for a User.",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def revoke_agent_access(
    agent_id: UUID,
    revoke_from_user_id: UUID,
    user: UserIdentity = Depends(authenticate_user),
    session: AsyncSession = Depends(get_db_session),
) -> None:
    try:
        await delete_shared_agent_from_user(
            owner_user_id=user.user_id,
            shared_with_user_id=revoke_from_user_id,
            agent_id=agent_id,
            session=session,
        )
        return None
    except AgentNotFoundOrNotOwnedError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
    except AgentNotSharedWithUserError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e),
        )
