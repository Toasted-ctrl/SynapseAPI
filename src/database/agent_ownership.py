from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger

from .schemas.agent_configurations import AgentConfigurationSchema

log = get_logger()


class AgentNotFoundOrNotOwnedError(Exception):
    """Raised when an Agent does not exist or is not owned by the given User.

    This intentionally covers both cases with a single error so callers do
    not leak whether an Agent ID exists at all.
    """

    def __init__(self, agent_id: UUID, user_id: UUID):
        self.agent_id = agent_id
        self.user_id = user_id
        super().__init__(
            f"Agent {agent_id} does not exist or is not owned by User {user_id}"
        )


async def ensure_agent_owned_by_user(
    user_id: UUID,
    agent_id: UUID,
    session: AsyncSession,
) -> None:
    """Verifies that the Agent exists and is owned by the given User.

    Args:
        user_id: The ID of the User expected to own the Agent.
        agent_id: The ID of the Agent to check.
        session: The async database session.

    Raises:
        AgentNotFoundOrNotOwnedError: If no Agent with the given ID is owned
            by the given User.
    """
    exists = (
        await session.execute(
            select(AgentConfigurationSchema.id).where(
                AgentConfigurationSchema.id == agent_id,
                AgentConfigurationSchema.owner_user_id == user_id,
            )
        )
    ).scalar_one_or_none()
    if exists is None:
        raise AgentNotFoundOrNotOwnedError(agent_id=agent_id, user_id=user_id)
