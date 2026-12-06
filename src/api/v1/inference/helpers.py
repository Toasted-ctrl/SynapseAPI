from dataclasses import dataclass

from fastapi import HTTPException, status

from api.v1.inference.models import TranslationModel, VectorEmbeddingModel
from api.v1.playground.models import AgentModel, AgentTools, DecisionAgentModel
from core.model_types import ModelType, model_config
from database.providers import ProviderConfiguration, UserProviderRegistry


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


async def get_provider_configuration(
    user_provider_registry: UserProviderRegistry,
    settings: ConversationSettings
    | DecisionSettings
    | TranslationSettings
    | VectorEmbeddingSettings,
    model_type: ModelType,
) -> ProviderConfiguration:
    """Retrieves the ProviderConfiguration required for the inference request.
    Raises an error if not configured, or the Provider does not support the model."""
    if settings.model.provider not in user_provider_registry.names:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unsupported provider: {settings.model.provider}",
        )
    if settings.model.provider in user_provider_registry.not_configured:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Provider not configured: {settings.model.provider}",
        )
    await _validate_supported_model(
        provider=settings.model.provider,
        model_name=settings.model.name,
        model_type=model_type,
    )
    return user_provider_registry[settings.model.provider]
