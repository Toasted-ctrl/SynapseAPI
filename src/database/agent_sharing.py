from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.playground.models import AgentType
from core.logging import get_logger

from .agent import AgentConfigurationLimited
from .agent_ownership import AgentNotFoundOrNotOwnedError, ensure_agent_owned_by_user
from .schemas.agent_configurations import AgentConfigurationSchema
from .schemas.agent_sharing import AgentSharingSchema
from .schemas.user_person import UserSchema


class AgentAlreadySharedError(ValueError):
    """The Agent is already shared with the User."""

    pass


class AgentOwnedByUserError(ValueError):
    """The Agent attempted to be shared with the User is already owned by the User."""

    pass


class UserNotFoundError(ValueError):
    """The User does not exist."""

    pass


log = get_logger()


async def insert_share_agent_with_user_id(
    owner_user_id: UUID, agent_id: UUID, share_with_user_id: UUID, session: AsyncSession
) -> UUID:
    """Shares an Agent with a User. Returns the agent_id on success."""
    agent = (
        await session.execute(
            select(AgentConfigurationSchema).where(
                AgentConfigurationSchema.owner_user_id == owner_user_id,
                AgentConfigurationSchema.id == agent_id,
            )
        )
    ).scalar_one_or_none()
    if not agent:
        raise AgentNotFoundOrNotOwnedError(
            f"Agent {agent_id} does not exist or is not owned by user {owner_user_id}."
        )
    if owner_user_id == share_with_user_id:
        raise AgentOwnedByUserError("Agents cannot be shared with their owner.")

    user_exists = (
        await session.execute(
            select(UserSchema).where(UserSchema.id == share_with_user_id)
        )
    ).scalar_one_or_none()
    if not user_exists:
        raise UserNotFoundError(f"User {share_with_user_id} does not exist.")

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
        log.debug(
            f"Agent {agent_id} already shared with {share_with_user_id}: {str(e)}"
        )
        raise AgentAlreadySharedError(
            f"Agent {agent_id} already shared with {share_with_user_id}."
        )

    await session.refresh(share)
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
        raise AgentNotFoundOrNotOwnedError(
            f"Agent {agent_id} not shared with User {shared_with_user_id}"
        )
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
    log.debug(f"Found {len(agents)} agents shared with user '{user_id}'")
    return [AgentConfigurationLimited(id=agent.id, name=agent.name) for agent in agents]
