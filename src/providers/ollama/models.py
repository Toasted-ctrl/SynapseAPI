from ollama import AsyncClient

from core.logging import get_logger
from core.model_types import (
    empty_models_by_expertise,
    filter_models_by_expertise,
    model_config,
)

log = get_logger()


async def get_models(provider_name: str, base_url: str) -> dict[str, list[str]]:
    """Fetches and returns a dictionary of available models for the Ollama instance that are
    active for the Provider, subdivided by model 'Expertise'.
    Will return a dictionary with empty lists, if a connection error with the Ollama instance would occur."""
    try:
        async with AsyncClient(host=base_url) as client:
            response = await client.list()
    except ConnectionError:
        log.warning(f"Ollama Provider at {base_url} is unreachable, skipping ...")
        return empty_models_by_expertise()
    allowed = await model_config.provider_models(provider_name)
    return filter_models_by_expertise(
        available=(model.model for model in response.models), allowed=allowed
    )
