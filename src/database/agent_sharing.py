from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.playground.models import AgentType
from core.logging import get_logger

from ._integrity import is_unique_violation
from .agent import AgentConfigurationLimited
from .agent_ownership import ensure_agent_owned_by_user
from .schemas.agent_configurations import AgentConfigurationSchema
from .schemas.agent_sharing import AgentSharingSchema
from .user import ensure_user_exists

log = get_logger()

AGENT_SHARING_PK = "agent_sharing_pkey"


class AgentSharingError(Exception):
    """Base exception for all agent sharing errors."""

    pass


class AgentAlreadySharedError(AgentSharingError):
    """The Agent is already shared with the User."""

    def __init__(self, agent_id: UUID, user_id: UUID):
        super().__init__(f"Agent {agent_id} is already shared with user {user_id}")


class AgentOwnedByUserError(AgentSharingError):
    """The Agent attempted to be shared with the User is already owned by the User."""

    def __init__(self):
        super().__init__("Agents cannot be shared with their owner")


class AgentNotSharedWithUserError(AgentSharingError):
    """The Agent is not shared with the specified User."""

    def __init__(self, agent_id: UUID, user_id: UUID):
        super().__init__(f"Agent {agent_id} is not shared with user {user_id}")


async def insert_share_agent_with_user_id(
    owner_user_id: UUID, agent_id: UUID, share_with_user_id: UUID, session: AsyncSession
) -> UUID:
    """Shares an Agent with a User. Returns the agent_id on success.

    Raises:
        AgentAlreadySharedError: If the Agent is already shared with the User.
        IntegrityError: Any other integrity violation (e.g. a foreign key
            violation), re-raised unchanged.
    """
    await ensure_agent_owned_by_user(
        user_id=owner_user_id, agent_id=agent_id, session=session
    )
    if owner_user_id == share_with_user_id:
        raise AgentOwnedByUserError()
    await ensure_user_exists(session=session, user_id=share_with_user_id)
    share = AgentSharingSchema(
        agent_id=agent_id,
        user_id=share_with_user_id,
        owner_user_id=owner_user_id,
        created_by=str(owner_user_id),
    )
    session.add(share)
    try:
        await session.flush()
    except IntegrityError as e:
        if is_unique_violation(e, AGENT_SHARING_PK):
            log.debug(f"Agent {agent_id} already shared with {share_with_user_id}.")
            raise AgentAlreadySharedError(agent_id, share_with_user_id) from e
        raise
    return agent_id


async def select_users_agent_access_by_agent_id(
    owner_user_id: UUID, agent_id: UUID, session: AsyncSession
) -> list[UUID]:
    """Retrieves a list of User ids with which the Agent is shared. Requires the Agent to be owned by the indicated User."""
    await ensure_agent_owned_by_user(
        user_id=owner_user_id, agent_id=agent_id, session=session
    )
    users = await session.scalars(
        select(AgentSharingSchema.user_id).where(
            AgentSharingSchema.agent_id == agent_id
        )
    )
    return list(users.all())


async def delete_shared_agent_from_user(
    owner_user_id: UUID,
    shared_with_user_id: UUID,
    agent_id: UUID,
    session: AsyncSession,
) -> bool:
    """Removes shared access to an Agent from a User."""
    await ensure_agent_owned_by_user(
        user_id=owner_user_id, agent_id=agent_id, session=session
    )
    sharing = (
        await session.execute(
            select(AgentSharingSchema).where(
                AgentSharingSchema.agent_id == agent_id,
                AgentSharingSchema.owner_user_id == owner_user_id,
                AgentSharingSchema.user_id == shared_with_user_id,
            )
        )
    ).scalar_one_or_none()
    if not sharing:
        raise AgentNotSharedWithUserError(agent_id, shared_with_user_id)
    await session.delete(sharing)
    await session.flush()
    return True


async def select_agents_shared_with_user(
    session: AsyncSession,
    user_id: UUID,
    agent_type: AgentType | None = None,
) -> list[AgentConfigurationLimited]:
    """Returns all agents shared with the given user (id and name).

    Args:
        session: The async database session
        user_id: The user ID to find shared agents for
        agent_type: Optional filter for agent type ('Conversational' or 'Decision')

    Returns:
        List of AgentConfigurationLimited objects (id and name) ordered by name
    """
    query = (
        select(AgentConfigurationSchema.id, AgentConfigurationSchema.name)
        .join(
            AgentSharingSchema,
            AgentSharingSchema.agent_id == AgentConfigurationSchema.id,
        )
        .where(AgentSharingSchema.user_id == user_id)
    )
    if agent_type is not None:
        query = query.where(AgentConfigurationSchema.agent_type == agent_type)
    query = query.order_by(AgentConfigurationSchema.name)
    agents = (await session.execute(query)).all()
    log.debug(f"Found {len(agents)} agents shared with user '{user_id}'.")
    return [AgentConfigurationLimited(id=agent.id, name=agent.name) for agent in agents]
