from google import genai
from google.genai.errors import ClientError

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
    """Returns all Google Gemini models available to the API Key that are active for the Provider."""
    log.debug(f"Fetching Google models with key '{encrypted_api_key[:10]}'...")
    try:
        async with genai.Client(
            api_key=decrypt(content=encrypted_api_key)
        ).aio as client:
            models = [
                model.name.removeprefix("models/")
                async for model in await client.models.list()
                if model.name
            ]
            allowed = await model_config.provider_models(provider_name)
            return filter_models_by_expertise(available=models, allowed=allowed)
    except ClientError as e:
        log.debug(f"Could not retrieve Google models: {e}")
        return empty_models_by_expertise()
