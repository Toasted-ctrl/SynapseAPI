from openai import AsyncOpenAI, AuthenticationError

from core.logging import get_logger
from core.model_types import (
    empty_models_by_expertise,
    filter_models_by_expertise,
    model_config,
)
from security.encryption import decrypt

log = get_logger()


async def get_models(
    provider_name: str, encrypted_api_key: str, base_url: str
) -> dict[str, list[str]]:
    """Fetches and returns all models supported by the API Key that are active for the Provider.
    This method will work for both OpenAI as well as Melious and Z.ai endpoints."""
    log.debug(
        f"Fetching models for Provider URL '{base_url}' with API Key '{encrypted_api_key[:10]}'..."
    )
    try:
        async with AsyncOpenAI(
            api_key=decrypt(content=encrypted_api_key), base_url=base_url
        ) as client:
            models = await client.models.list()
            allowed = await model_config.provider_models(provider_name)
            return filter_models_by_expertise(
                available=(model.id for model in models.data), allowed=allowed
            )
    except AuthenticationError as e:
        log.debug(f"Could not retrieve OpenAI models: {e!s}")
        return empty_models_by_expertise()
