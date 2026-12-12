from httpx import ConnectError, ConnectTimeout
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from core.model_types import model_config
from database.provider_configurations import select_all_provider_configurations

from .anthropic.models import get_models as get_models_anthropic
from .google.models import get_models as get_models_google
from .ollama.models import get_models as get_models_ollama
from .openai.models import get_models as get_models_openai

log = get_logger()


async def get_all_models(
    session: AsyncSession,
) -> dict[str, dict[str, list[dict[str, str]]]]:
    """Returns a dictionary of all LLM providers, separated by provider.
    Per provider, all models are listed by area of expertise
    (e.g., chat_completion, translation, vector_embedding), each as
    {"model_id": ..., "name": ...} with the human friendly name."""
    p_reg = await select_all_provider_configurations(session=session)
    all_m = {}
    for p in p_reg:
        if p.requires_api_key and not p.api_key_configured:
            log.debug(f"Provider '{p.name}' not configured, skipping...")
            continue
        try:
            if p.langchain_con == "ChatOllama":
                mds = await get_models_ollama(provider_name=p.name, base_url=p.base_url)
            # The remaining connectors all need an API key to list models.
            elif p.encrypted_api_key is None:
                log.debug(f"Provider '{p.name}' has no API key, skipping...")
                continue
            # Anthropic based connectors
            elif p.langchain_con == "ChatAnthropic":
                mds = await get_models_anthropic(
                    provider_name=p.name, encrypted_api_key=p.encrypted_api_key
                )
            # Google based connectors
            elif p.langchain_con == "ChatGoogleGenerativeAI":
                mds = await get_models_google(
                    provider_name=p.name, encrypted_api_key=p.encrypted_api_key
                )
            # OpenAI based connectors
            elif p.langchain_con == "ChatOpenAI":
                mds = await get_models_openai(
                    provider_name=p.name,
                    encrypted_api_key=p.encrypted_api_key,
                    base_url=p.base_url,
                )
            else:
                continue
            names = await model_config.provider_models(p.name)
            all_m[p.name] = {
                expertise: [
                    {"model_id": m, "name": names.get(expertise, {}).get(m, m)}
                    for m in model_ids
                ]
                for expertise, model_ids in mds.items()
            }
        except ConnectTimeout, ConnectError:
            continue
    return all_m
