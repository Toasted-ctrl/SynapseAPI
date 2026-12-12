from anthropic import AsyncAnthropic, AuthenticationError

from core.logging import get_logger
from core.model_types import (
    empty_models_by_expertise,
    filter_models_by_expertise,
    model_config,
)
from security.encryption import decrypt

log = get_logger()


async def get_models(
    provider_name: str, encrypted_api_key: str
) -> dict[str, list[str]]:
    """Returns all Anthropic models available to the API Key that are active for the Provider."""
    log.debug(f"Fetching Anthropic models with key '{encrypted_api_key[:10]}'...")
    try:
        async with AsyncAnthropic(api_key=decrypt(content=encrypted_api_key)) as client:
            models = await client.models.list()
            allowed = await model_config.provider_models(provider_name)
            return filter_models_by_expertise(
                available=(model.id for model in models.data), allowed=allowed
            )
    except AuthenticationError as e:
        log.debug(f"Could not retrieve Anthropic models: {e}")
        return empty_models_by_expertise()
