from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from core.logging import get_logger
from providers.dataclasses import LangChainCon
from security.encryption import decrypt

log = get_logger()


def build_llm(
    langchain_con: LangChainCon,
    model: str,
    base_url: str,
    temperature: float | None,
    top_k: int | None,
    top_p: float | None,
    encrypted_api_key: str | None,
    max_output_tokens: int | None = None,
    use_responses_api: bool = False,
) -> BaseChatModel:
    """Construct the correct LangChain chat model for the given provider.

    use_responses_api only applies to ChatOpenAI. When False, LangChain decides
    per request (it still picks the Responses API for Responses-only models such
    as gpt-5-pro), so this flag only ever forces it on, never off. On the Responses
    API, OpenAI doesn't store the responses and returns reasoning encrypted.
    """
    common_kwargs = {
        "model": model,
        "base_url": base_url,
        "temperature": temperature,
        "top_p": top_p,
    }
    log.debug(f"Constructing Chat Model for langchain_con: {langchain_con}...")
    match langchain_con:
        case LangChainCon.ANTHROPIC:
            if encrypted_api_key is None:
                raise ValueError("encrypted_api_key is required for ChatAnthropic")
            return ChatAnthropic(
                api_key=decrypt(encrypted_api_key),
                top_k=top_k,
                **common_kwargs,
                max_tokens=max_output_tokens,
                stream_usage=True,
            )
        case LangChainCon.OPENAI:
            if encrypted_api_key is None:
                raise ValueError("encrypted_api_key is required for ChatOpenAI")
            llm = ChatOpenAI(
                api_key=decrypt(encrypted_api_key),
                **common_kwargs,
                max_completion_tokens=max_output_tokens,
                stream_usage=True,
                use_responses_api=True if use_responses_api else None,
            )
            # Read after construction, as LangChain sets it for Responses-only models
            if llm.use_responses_api:
                # Conversations are rebuilt from the checkpoints, so OpenAI needn't
                # store them. Reasoning is then only replayed if it's encrypted.
                # Not for Chat Completions: include would force the Responses API.
                llm.store = False
                llm.include = ["reasoning.encrypted_content"]
            return llm
        case LangChainCon.GOOGLE:
            if encrypted_api_key is None:
                raise ValueError(
                    "encrypted_api_key is required for ChatGoogleGenerativeAI"
                )
            # stream_usage is not available for ChatGoogleGenerativeAI.
            # token usage provided by default.
            return ChatGoogleGenerativeAI(
                api_key=decrypt(encrypted_api_key),
                model=model,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                max_output_tokens=max_output_tokens,
            )
        case LangChainCon.OLLAMA:
            # Ollama is local — no API key needed
            # No token count is needed either, no cost needs to be calculated
            return ChatOllama(
                top_k=top_k,
                **common_kwargs,
                num_predict=max_output_tokens,
            )
        case _:
            log.warning(f"Unsupported LangChain Chat Model: '{langchain_con}' ...")
            raise ValueError(f"Unsupported provider: {langchain_con}")
