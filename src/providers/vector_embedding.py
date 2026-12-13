from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings

from core.logging import get_logger
from core.model_types import ModelType, model_config
from providers.dataclasses import LangChainCon
from security.encryption import decrypt

log = get_logger()


def _build_embedding_model(
    langchain_con: LangChainCon,
    model: str,
    base_url: str,
    dimensions: int | None = None,
    encrypted_api_key: str | None = None,
) -> OllamaEmbeddings | OpenAIEmbeddings:
    """Construct the correct LangChain embedding model for the given connector.

    Returns an OllamaEmbeddings for OLLAMA connectors, or an OpenAIEmbeddings
    for OPENAI connectors (requires encrypted_api_key, decrypted before use).

    Provider quirks handled here: Mistral rejects the 'dimensions' parameter,
    so it is dropped for Mistral base URLs; and check_embedding_ctx_length is
    disabled for Melious and Mistral, whose APIs do not support it.

    Raises:
        ValueError: If an OpenAI connector is used without encrypted_api_key.
        NotImplementedError: If the connector has no embedding support.
    """

    common_kwargs = {"model": model, "base_url": base_url, "dimensions": dimensions}
    log.debug(f"Instantiating embedding model with langchain_con {langchain_con}.")
    match langchain_con:
        case LangChainCon.OLLAMA:
            return OllamaEmbeddings(**common_kwargs)
        case LangChainCon.OPENAI:
            if encrypted_api_key is None:
                raise ValueError("encrypted_api_key is required for OpenAIEmbeddings")
            if "mistral" in base_url.lower():  # Mistral rejects the 'dimensions' param.
                common_kwargs.pop("dimensions", None)
            return OpenAIEmbeddings(
                **common_kwargs,
                openai_api_key=decrypt(encrypted_api_key),
                check_embedding_ctx_length=not any(
                    x in base_url.lower() for x in ("melious", "mistral")
                ),
            )
        case _:
            raise NotImplementedError(f"Embedding not supported for '{langchain_con}'")


async def get_embedding(
    provider: str,
    langchain_con: LangChainCon,
    model: str,
    prompt: str,
    base_url: str,
    dimensions: int | None = None,
    encrypted_api_key: str | None = None,
) -> list[float]:
    """Generate a vector embedding for the prompt via the given provider and model.

    The model is first validated against the provider's configured
    VECTOR_EMBEDDING models, then instantiated with _build_embedding_model
    and queried asynchronously.

    Returns:
        The embedding vector as a list of floats.

    Raises:
        ValueError: If the model is not a recognized embedding model for the provider.
    """

    if model not in await model_config.models(provider, ModelType.VECTOR_EMBEDDING):
        raise ValueError(
            f"Model {model} not recognized as embedding model by Provider {provider}"
        )
    embedding = _build_embedding_model(
        langchain_con=langchain_con,
        model=model,
        base_url=base_url,
        dimensions=dimensions,
        encrypted_api_key=encrypted_api_key,
    )
    result = await embedding.aembed_query(prompt)
    log.debug(f"Embedding completed (starts with {result[:3]}), returning embedding.")
    return result
