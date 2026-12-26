from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import UUID

from fastapi import HTTPException, status
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.inference.models import TranslationModel, VectorEmbeddingModel
from api.v1.playground.models import AgentModel, AgentTools, DecisionAgentModel
from core.config import config
from core.model_types import ModelType, model_config
from database.mcp_access import select_active_mcp_servers_by_user_id
from database.message_threads import (
    ThreadNotFoundError,
    insert_message_thread,
    select_message_thread_by_thread_id,
)
from database.provider_configurations import (
    ProviderKeyConfiguration,
    ProviderKeyRegistry,
)
from database.user_usage import (
    UserSpendLimit,
    UserSpendSummary,
    select_user_spend_limit_by_user_id,
    select_user_spend_within_period,
)
from security.encryption import EncryptedSerializer

encryption_serde = EncryptedSerializer(key=config.CHECKPOINT_ENCRYPTION_KEY)


@dataclass(frozen=True)
class ConversationSettings:
    model: AgentModel
    system_prompt: str | None
    tools: AgentTools
    stop_sequence: list[str] | None = None


@dataclass(frozen=True)
class DecisionSettings:
    model: DecisionAgentModel


@dataclass(frozen=True)
class TranslationSettings:
    model: TranslationModel


@dataclass(frozen=True)
class VectorEmbeddingSettings:
    model: VectorEmbeddingModel


async def _validate_supported_model(
    provider: str, model_name: str, model_type: ModelType
) -> None:
    """Raises a 404 unless the model is active for this expertise on this Provider."""
    if model_name not in await model_config.models(provider, model_type):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unsupported {model_type} model for provider '{provider}': {model_name}",
        )


@asynccontextmanager
async def open_checkpointer() -> AsyncGenerator[AsyncPostgresSaver]:
    """Opens the checkpointer that stores the messages of threads, encrypted."""
    async with AsyncPostgresSaver.from_conn_string(
        conn_string=config.PG_CHECKPOINTER_URL, serde=encryption_serde
    ) as checkpointer:
        yield checkpointer


async def get_provider_configuration(
    provider_registry: ProviderKeyRegistry,
    settings: ConversationSettings
    | DecisionSettings
    | TranslationSettings
    | VectorEmbeddingSettings,
    model_type: ModelType,
) -> ProviderKeyConfiguration:
    """Retrieves the ProviderKeyConfiguration required for the inference request.
    Raises an error if not configured, or the Provider does not support the model."""
    if settings.model.provider not in provider_registry.names:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unsupported provider: {settings.model.provider}",
        )
    if settings.model.provider in provider_registry.not_configured:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Provider not configured: {settings.model.provider}",
        )
    await _validate_supported_model(
        provider=settings.model.provider,
        model_name=settings.model.name,
        model_type=model_type,
    )
    return provider_registry[settings.model.provider]


async def ensure_mcp_access(
    user_id: UUID, mcp_ids: list[UUID], session: AsyncSession
) -> None:
    """Raises a 403 if any of the given MCP ids is not active or not granted to the User."""
    if not mcp_ids:
        return
    allowed = {
        mcp.id
        for mcp in await select_active_mcp_servers_by_user_id(
            user_id=user_id, session=session
        )
    }
    denied = [str(mcp_id) for mcp_id in mcp_ids if mcp_id not in allowed]
    if denied:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"User does not have access to MCP(s): {', '.join(denied)}",
        )


async def resolve_thread_id(
    session: AsyncSession,
    user_id: UUID,
    thread_id: UUID | None = None,
) -> UUID:
    """Returns thread_id if it exists for the User, creating a new thread when
    thread_id is None. Raises a 404 if thread_id is unknown or belongs to
    another User."""
    if not thread_id:
        return await insert_message_thread(session=session, user_id=user_id)
    try:
        return await select_message_thread_by_thread_id(
            session=session, thread_id=thread_id, user_id=user_id
        )
    except ThreadNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e


async def resolve_user_spend(session: AsyncSession, user_id: UUID) -> None:
    """Raises a 429 if the User's spend for the current calendar month (UTC)
    has reached their configured limit, or if the limit is 0 (no spend
    allowed at all). Returns None when the User has no limit or is still
    below it."""
    limit: UserSpendLimit = await select_user_spend_limit_by_user_id(
        session=session, user_id=user_id
    )
    if not limit.has_limit:
        return None
    if limit.spend_limit_usd == Decimal("0"):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Spend limit enforced with spend_limit_usd of 0: no spend allowed. Please contact your Administrator.",
        )
    now = datetime.now(UTC)
    from_date = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    to_date = (from_date + timedelta(days=32)).replace(day=1)
    spend: UserSpendSummary = await select_user_spend_within_period(
        session=session, from_date=from_date, to_date=to_date, user_id=user_id
    )
    if spend.total_spend_usd < limit.spend_limit_usd:
        return None
    raise HTTPException(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        detail=f"Reached monthly spend limit: USD {limit.spend_limit_usd}",
    )
