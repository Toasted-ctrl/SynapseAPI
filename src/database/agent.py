import json
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.playground.models import (
    AgentConfigurationCreate,
    AgentConfigurationRead,
    AgentType,
    DecisionAgentConfigurationCreate,
    DecisionAgentConfigurationRead,
)
from core.logging import get_logger
from security.encryption import decrypt, encrypt

from ._integrity import is_unique_violation
from .mcp_servers import select_active_mcps_by_mcp_ids
from .schemas.agent_configurations import AgentConfigurationSchema
from .schemas.agent_sharing import AgentSharingSchema

log = get_logger()


# Each configuration minus COLUMN_FIELDS is stored as JSON in
# AgentConfigurationSchema.settings, so:
# New fields must have a default so rows stored before the field existed still validate.
# Breaking changes (renames, removals, changed meaning) bump the type's settings version
# and get an upgrade step in _upgrade_settings.
# Unknown keys are dropped (Pydantic's default), so removed fields don't break old rows.
# Version 2 introduced encryption for Conversational settings data.
CURRENT_SETTINGS_VERSION = 2
DECISION_SETTINGS_VERSION = 1

NAME_UNIQUE_CONSTRAINT = "uq_agent_configs_owner_name"

# Fields stored in their own AgentConfigurationSchema columns rather than in settings.
# description is stored encrypted in AgentConfigurationSchema.description.
COLUMN_FIELDS = {"name", "description"}


class AgentNotFoundError(Exception):
    """The agent does not exist or is not owned by the user."""

    def __init__(self, agent_id: UUID):
        self.agent_id = agent_id
        super().__init__(f"Unable to locate Agent with ID {agent_id}")


class AgentNameConflictError(Exception):
    """The user already has an agent with this name."""

    def __init__(self, agent_name: str, user_id: UUID):
        self.agent_name = agent_name
        self.user_id = user_id
        super().__init__(f"Agent with name '{agent_name}' already exists")


class AgentReferenceError(Exception):
    """The configuration references a record (e.g. an MCP server) that does not exist."""


@dataclass(frozen=True)
class AgentConfigurationLimited:
    id: UUID
    name: str


def _upgrade_settings(settings: dict[str, Any], current_version: int) -> dict[str, Any]:
    """Decrypts encrypted settings and brings stored settings JSON up to current_version."""
    # Handle encrypted data
    if settings.get("__encrypted__"):
        decrypted_json = decrypt(settings["data"])
        settings = json.loads(decrypted_json)

    version = settings.get("version", 1)
    if version > current_version:
        raise ValueError(f"Unsupported agent settings version '{version}'")
    return settings


def _to_settings(config: BaseModel, version: int) -> dict[str, Any]:
    """Serialises and encrypts a configuration to the JSON stored in
    AgentConfigurationSchema.settings."""
    settings_dict = {
        "version": version,
        **config.model_dump(mode="json", exclude=COLUMN_FIELDS),
    }
    # Store as encrypted string in a wrapper dict
    return {"__encrypted__": True, "data": encrypt(json.dumps(settings_dict))}


def _encrypt_description(description: str | None) -> str | None:
    return encrypt(description) if description else None


def _decrypt_description(encrypted_description: str | None) -> str | None:
    return decrypt(encrypted_description) if encrypted_description else None


def _row_fields(
    agent: AgentConfigurationSchema, current_version: int
) -> dict[str, Any]:
    """The decrypted settings and column fields of an AgentConfigurationSchema row."""
    return {
        **_upgrade_settings(agent.settings, current_version),
        "id": agent.id,
        "name": agent.name,
        "description": _decrypt_description(agent.description),
    }


def _to_configuration(
    agent: AgentConfigurationSchema, is_encrypted: bool = False
) -> AgentConfigurationRead:
    """Converts an AgentConfigurationSchema row to an AgentConfigurationRead, with
    optional encryption flag."""
    return AgentConfigurationRead.model_validate(
        {
            **_row_fields(agent, CURRENT_SETTINGS_VERSION),
            "is_encrypted": is_encrypted,
        }
    )


def _to_decision_configuration(
    agent: AgentConfigurationSchema,
) -> DecisionAgentConfigurationRead:
    """Converts an AgentConfigurationSchema row to a DecisionAgentConfigurationRead."""
    return DecisionAgentConfigurationRead.model_validate(
        _row_fields(agent, DECISION_SETTINGS_VERSION)
    )


async def _validate_references(
    session: AsyncSession, config: AgentConfigurationCreate
) -> None:
    """Raises AgentReferenceError if the configuration references MCPs that do not
    exist or are disabled."""
    mcp_ids = config.tools.mcp_ids
    active = {
        mcp.id
        for mcp in await select_active_mcps_by_mcp_ids(session=session, mcp_ids=mcp_ids)
    }
    unavailable = [str(mcp_id) for mcp_id in mcp_ids if mcp_id not in active]
    if unavailable:
        raise AgentReferenceError(
            f"MCP(s) {', '.join(unavailable)} do not exist or are disabled."
        )


async def _flush_or_name_taken(session: AsyncSession, name: str, user_id: UUID) -> None:
    """Flushes, turning a unique name violation (e.g. from a concurrent request that
    passed _ensure_name_available at the same time) into AgentNameConflictError."""
    try:
        await session.flush()
    except IntegrityError as e:
        if is_unique_violation(e, NAME_UNIQUE_CONSTRAINT):
            raise AgentNameConflictError(agent_name=name, user_id=user_id) from e
        raise


async def _select_owned_agent_row(
    session: AsyncSession,
    user_id: UUID,
    agent_id: UUID,
    agent_type: AgentType,
) -> AgentConfigurationSchema | None:
    return (
        await session.execute(
            select(AgentConfigurationSchema).where(
                AgentConfigurationSchema.id == agent_id,
                AgentConfigurationSchema.owner_user_id == user_id,
                AgentConfigurationSchema.agent_type == agent_type,
            )
        )
    ).scalar_one_or_none()


async def _get_agent_row(
    session: AsyncSession,
    user_id: UUID,
    agent_id: UUID,
    agent_type: AgentType,
) -> AgentConfigurationSchema:
    agent = await _select_owned_agent_row(
        session=session, user_id=user_id, agent_id=agent_id, agent_type=agent_type
    )
    if not agent:
        log.debug(
            f"Could not locate '{agent_type}' agent with id '{agent_id}' for user '{user_id}'."
        )
        raise AgentNotFoundError(agent_id=agent_id)
    return agent


async def _get_agent_row_shared_with_user(
    session: AsyncSession,
    user_id: UUID,
    agent_id: UUID,
    agent_type: AgentType,
) -> AgentConfigurationSchema:
    agent = (
        await session.execute(
            select(AgentConfigurationSchema)
            .join(
                AgentSharingSchema,
                AgentSharingSchema.agent_id == AgentConfigurationSchema.id,
            )
            .where(
                AgentConfigurationSchema.id == agent_id,
                AgentConfigurationSchema.agent_type == agent_type,
                AgentSharingSchema.user_id == user_id,
            )
        )
    ).scalar_one_or_none()
    if not agent:
        log.debug(
            f"Could not locate '{agent_type}' agent with id '{agent_id}' shared with user '{user_id}'."
        )
        raise AgentNotFoundError(agent_id=agent_id)
    return agent


async def _get_agent_row_owned_by_or_shared_with_user(
    session: AsyncSession,
    user_id: UUID,
    agent_id: UUID,
    agent_type: AgentType,
) -> AgentConfigurationSchema:
    """Returns the agent if the user owns it, or else if it's shared with them.

    Not owning it is the normal case for shared agents, so only a miss on both is
    logged (by the shared lookup).
    """
    agent = await _select_owned_agent_row(
        session=session, user_id=user_id, agent_id=agent_id, agent_type=agent_type
    )
    if agent:
        return agent
    return await _get_agent_row_shared_with_user(
        session=session, user_id=user_id, agent_id=agent_id, agent_type=agent_type
    )


async def _ensure_name_available(
    session: AsyncSession, user_id: UUID, name: str
) -> None:
    existing = (
        await session.execute(
            select(AgentConfigurationSchema.id).where(
                AgentConfigurationSchema.owner_user_id == user_id,
                AgentConfigurationSchema.name == name,
            )
        )
    ).scalar_one_or_none()
    if existing:
        raise AgentNameConflictError(agent_name=name, user_id=user_id)


async def _create_agent_row(
    session: AsyncSession,
    user_id: UUID,
    agent_type: AgentType,
    name: str,
    description: str | None,
    settings: dict[str, Any],
) -> AgentConfigurationSchema:
    agent = AgentConfigurationSchema(
        owner_user_id=user_id,
        name=name,
        description=_encrypt_description(description),
        agent_type=agent_type,
        settings=settings,
    )
    session.add(agent)
    await _flush_or_name_taken(session=session, name=name, user_id=user_id)
    log.debug(f"Created '{agent_type}' agent '{agent.id}' for user '{user_id}'.")
    return agent


async def _rename_agent_row(
    session: AsyncSession, user_id: UUID, agent: AgentConfigurationSchema, name: str
) -> None:
    if name != agent.name:
        await _ensure_name_available(session=session, user_id=user_id, name=name)
        agent.name = name


async def _update_agent_row(
    session: AsyncSession,
    user_id: UUID,
    agent: AgentConfigurationSchema,
    description: str | None,
    settings: dict[str, Any],
) -> None:
    agent.description = _encrypt_description(description)
    agent.settings = settings
    await _flush_or_name_taken(session=session, name=agent.name, user_id=user_id)
    log.debug(f"Updated '{agent.agent_type}' agent '{agent.id}'")


async def create_agent_configuration(
    session: AsyncSession, user_id: UUID, config: AgentConfigurationCreate
) -> AgentConfigurationRead:
    """Stores a new Conversational agent configuration for the user."""
    await _ensure_name_available(session=session, user_id=user_id, name=config.name)
    await _validate_references(session=session, config=config)
    agent = await _create_agent_row(
        session=session,
        user_id=user_id,
        agent_type=AgentType.CONVERSATIONAL,
        name=config.name,
        description=config.description,
        settings=_to_settings(config, CURRENT_SETTINGS_VERSION),
    )
    # New agents are always encrypted
    return _to_configuration(agent, is_encrypted=True)


async def get_agent_configuration(
    session: AsyncSession, user_id: UUID, agent_id: UUID
) -> AgentConfigurationRead:
    """Fetches a Conversational agent configuration owned by or shared with the user."""
    agent = await _get_agent_row_owned_by_or_shared_with_user(
        session=session,
        user_id=user_id,
        agent_id=agent_id,
        agent_type=AgentType.CONVERSATIONAL,
    )
    # Check encryption status from raw settings BEFORE decryption
    is_encrypted = agent.settings.get("__encrypted__", False)
    return _to_configuration(agent, is_encrypted=is_encrypted)


async def update_agent_configuration(
    session: AsyncSession,
    user_id: UUID,
    agent_id: UUID,
    config: AgentConfigurationCreate,
) -> AgentConfigurationRead:
    """Replaces a Conversational agent's configuration, including its name."""
    agent = await _get_agent_row(
        session=session,
        user_id=user_id,
        agent_id=agent_id,
        agent_type=AgentType.CONVERSATIONAL,
    )
    await _rename_agent_row(
        session=session, user_id=user_id, agent=agent, name=config.name
    )
    await _validate_references(session=session, config=config)
    await _update_agent_row(
        session=session,
        user_id=user_id,
        agent=agent,
        description=config.description,
        settings=_to_settings(config, CURRENT_SETTINGS_VERSION),
    )
    # Updated agents are now encrypted
    return _to_configuration(agent, is_encrypted=True)


async def create_decision_agent_configuration(
    session: AsyncSession, user_id: UUID, config: DecisionAgentConfigurationCreate
) -> DecisionAgentConfigurationRead:
    """Stores a new Decision agent configuration for the user."""
    await _ensure_name_available(session=session, user_id=user_id, name=config.name)
    agent = await _create_agent_row(
        session=session,
        user_id=user_id,
        agent_type=AgentType.DECISION,
        name=config.name,
        description=config.description,
        settings=_to_settings(config, DECISION_SETTINGS_VERSION),
    )
    return _to_decision_configuration(agent)


async def get_decision_agent_configuration(
    session: AsyncSession, user_id: UUID, agent_id: UUID
) -> DecisionAgentConfigurationRead:
    """Fetches a Decision agent configuration owned by or shared with the user."""
    agent = await _get_agent_row_owned_by_or_shared_with_user(
        session=session,
        user_id=user_id,
        agent_id=agent_id,
        agent_type=AgentType.DECISION,
    )
    return _to_decision_configuration(agent)


async def update_decision_agent_configuration(
    session: AsyncSession,
    user_id: UUID,
    agent_id: UUID,
    config: DecisionAgentConfigurationCreate,
) -> DecisionAgentConfigurationRead:
    """Replaces a Decision agent's configuration, including its name."""
    agent = await _get_agent_row(
        session=session,
        user_id=user_id,
        agent_id=agent_id,
        agent_type=AgentType.DECISION,
    )
    await _rename_agent_row(
        session=session, user_id=user_id, agent=agent, name=config.name
    )
    await _update_agent_row(
        session=session,
        user_id=user_id,
        agent=agent,
        description=config.description,
        settings=_to_settings(config, DECISION_SETTINGS_VERSION),
    )
    return _to_decision_configuration(agent)


async def list_agents_owned_by_user(
    session: AsyncSession, user_id: UUID, agent_type: AgentType
) -> list[AgentConfigurationLimited]:
    """Returns all agents of the given type owned by the user (id and name)."""
    agents = (
        await session.execute(
            select(AgentConfigurationSchema.id, AgentConfigurationSchema.name)
            .where(
                AgentConfigurationSchema.owner_user_id == user_id,
                AgentConfigurationSchema.agent_type == agent_type,
            )
            .order_by(AgentConfigurationSchema.name)
        )
    ).all()
    log.debug(f"Found {len(agents)} '{agent_type}' agents for user '{user_id}'.")
    return [AgentConfigurationLimited(id=agent.id, name=agent.name) for agent in agents]


async def delete_agent_configuration(
    session: AsyncSession,
    user_id: UUID,
    agent_id: UUID,
    agent_type: AgentType,
) -> None:
    """Deletes an agent configuration of the given type owned by the user."""
    agent = await _get_agent_row(
        session=session, user_id=user_id, agent_id=agent_id, agent_type=agent_type
    )
    await session.delete(agent)
    await session.flush()
    log.debug(f"Deleted '{agent_type}' agent '{agent_id}' for user '{user_id}'")
