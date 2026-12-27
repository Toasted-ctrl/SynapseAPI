from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from providers.dataclasses import LangChainCon
from providers.llm import build_llm


class TestBuildLLM:
    """Tests for the build_llm function."""

    @pytest.fixture
    def mock_decrypt(self):
        """Mock decrypt function to return a test API key."""
        with patch("providers.llm.decrypt") as mock:
            mock.return_value = "test-api-key"
            yield mock

    @pytest.fixture
    def mock_chat_anthropic(self):
        """Mock ChatAnthropic class."""
        with patch("providers.llm.ChatAnthropic") as mock:
            yield mock

    @pytest.fixture
    def mock_chat_openai(self):
        """Mock ChatOpenAI class."""
        with patch("providers.llm.ChatOpenAI") as mock:
            yield mock

    @pytest.fixture
    def mock_chat_google_generative_ai(self):
        """Mock ChatGoogleGenerativeAI class."""
        with patch("providers.llm.ChatGoogleGenerativeAI") as mock:
            yield mock

    @pytest.fixture
    def mock_chat_ollama(self):
        """Mock ChatOllama class."""
        with patch("providers.llm.ChatOllama") as mock:
            yield mock

    @pytest.fixture
    def mock_log(self):
        """Mock log object."""
        with patch("providers.llm.log") as mock:
            yield mock

    # Tests for ChatAnthropic
    def test_build_anthropic_llm(self, mock_decrypt, mock_chat_anthropic):
        """Test building ChatAnthropic LLM with required API key."""
        mock_instance = MagicMock()
        mock_chat_anthropic.return_value = mock_instance

        result = build_llm(
            langchain_con=LangChainCon.ANTHROPIC,
            model="claude-3-sonnet",
            base_url="https://api.anthropic.com",
            temperature=0.7,
            top_k=5,
            top_p=0.9,
            encrypted_api_key="encrypted-key-123",
            max_output_tokens=1024,
        )

        assert result == mock_instance
        mock_chat_anthropic.assert_called_once_with(
            api_key="test-api-key",
            model="claude-3-sonnet",
            base_url="https://api.anthropic.com",
            temperature=0.7,
            top_p=0.9,
            top_k=5,
            max_tokens=1024,
            stream_usage=True,
        )
        mock_decrypt.assert_called_once_with("encrypted-key-123")

    def test_build_anthropic_llm_with_enum(self, mock_decrypt, mock_chat_anthropic):
        """Test building ChatAnthropic LLM using LangChainCon enum."""
        mock_instance = MagicMock()
        mock_chat_anthropic.return_value = mock_instance

        result = build_llm(
            langchain_con=LangChainCon.ANTHROPIC,
            model="claude-3-sonnet",
            base_url="https://api.anthropic.com",
            temperature=0.7,
            top_k=5,
            top_p=0.9,
            encrypted_api_key="encrypted-key-123",
        )

        assert result == mock_instance
        mock_chat_anthropic.assert_called_once()

    def test_build_anthropic_llm_missing_api_key(self, mock_chat_anthropic):
        """Test that ValueError is raised when API key is missing for ChatAnthropic."""
        with pytest.raises(
            ValueError, match="encrypted_api_key is required for ChatAnthropic"
        ):
            build_llm(
                langchain_con=LangChainCon.ANTHROPIC,
                model="claude-3-sonnet",
                base_url="https://api.anthropic.com",
                temperature=0.7,
                top_k=5,
                top_p=0.9,
                encrypted_api_key=None,
            )

    # Tests for ChatOpenAI
    def test_build_openai_llm(self, mock_decrypt, mock_chat_openai):
        """Test building ChatOpenAI LLM with required API key."""
        mock_instance = MagicMock()
        mock_chat_openai.return_value = mock_instance

        result = build_llm(
            langchain_con=LangChainCon.OPENAI,
            model="gpt-4",
            base_url="https://api.openai.com",
            temperature=0.8,
            top_k=None,
            top_p=0.85,
            encrypted_api_key="encrypted-openai-key",
            max_output_tokens=1024,
        )

        assert result == mock_instance
        mock_chat_openai.assert_called_once_with(
            api_key="test-api-key",
            model="gpt-4",
            base_url="https://api.openai.com",
            temperature=0.8,
            top_p=0.85,
            max_completion_tokens=1024,
            stream_usage=True,
            use_responses_api=None,
        )
        # top_k should not be passed to ChatOpenAI
        call_kwargs = mock_chat_openai.call_args.kwargs
        assert "top_k" not in call_kwargs
        mock_decrypt.assert_called_once_with("encrypted-openai-key")

    def test_build_openai_llm_with_enum(self, mock_decrypt, mock_chat_openai):
        """Test building ChatOpenAI LLM using LangChainCon enum."""
        mock_instance = MagicMock()
        mock_chat_openai.return_value = mock_instance

        result = build_llm(
            langchain_con=LangChainCon.OPENAI,
            model="gpt-4",
            base_url="https://api.openai.com",
            temperature=0.8,
            top_k=None,
            top_p=0.85,
            encrypted_api_key="encrypted-openai-key",
        )

        assert result == mock_instance
        mock_chat_openai.assert_called_once()

    def test_build_openai_llm_responses_api(self, mock_decrypt, mock_chat_openai):
        """use_responses_api=True forces ChatOpenAI onto the Responses API."""
        build_llm(
            langchain_con=LangChainCon.OPENAI,
            model="gpt-6.3-astra",
            base_url="https://api.openai.com/v1",
            temperature=None,
            top_k=None,
            top_p=None,
            encrypted_api_key="encrypted-openai-key",
            use_responses_api=True,
        )

        assert mock_chat_openai.call_args.kwargs["use_responses_api"] is True

    def test_build_openai_llm_responses_api_default_is_auto(
        self, mock_decrypt, mock_chat_openai
    ):
        """Without the flag, LangChain's own routing is kept (None, not False), so
        Responses-only models like gpt-5-pro still reach /v1/responses."""
        build_llm(
            langchain_con=LangChainCon.OPENAI,
            model="glm-4.6",
            base_url="https://api.z.ai/api/paas/v4",
            temperature=None,
            top_k=None,
            top_p=None,
            encrypted_api_key="encrypted-openai-key",
        )

        assert mock_chat_openai.call_args.kwargs["use_responses_api"] is None

    @pytest.mark.parametrize(
        ("model", "use_responses_api"),
        [("gpt-6.3-astra", True), ("gpt-5-pro", False)],
        ids=["flag", "responses-only-model"],
    )
    def test_build_openai_llm_responses_api_is_stateless(
        self, mock_decrypt, model, use_responses_api
    ):
        """On the Responses API, OpenAI doesn't store the response and returns
        reasoning encrypted, also when LangChain picks that API by itself."""
        llm = build_llm(
            langchain_con=LangChainCon.OPENAI,
            model=model,
            base_url="https://api.openai.com/v1",
            temperature=None,
            top_k=None,
            top_p=None,
            encrypted_api_key="encrypted-openai-key",
            use_responses_api=use_responses_api,
        )

        payload = llm._get_request_payload([HumanMessage("hi")])
        assert payload["store"] is False
        assert payload["include"] == ["reasoning.encrypted_content"]

    def test_build_openai_llm_stateless_replays_encrypted_reasoning(self, mock_decrypt):
        """Without stored items, reasoning is only replayed if it's encrypted, and
        no item ids are sent."""
        llm = build_llm(
            langchain_con=LangChainCon.OPENAI,
            model="gpt-6.3-astra",
            base_url="https://api.openai.com/v1",
            temperature=None,
            top_k=None,
            top_p=None,
            encrypted_api_key="encrypted-openai-key",
            use_responses_api=True,
        )
        reasoning = {"type": "reasoning", "id": "rs_1", "summary": []}
        history = [
            HumanMessage("hi"),
            AIMessage(
                content=[
                    {**reasoning, "encrypted_content": "gAAA"},
                    {**reasoning, "id": "rs_2"},
                    {"type": "text", "text": "hello", "id": "msg_1"},
                ],
                response_metadata={"model_provider": "openai"},
            ),
            HumanMessage("again"),
        ]

        items = llm._get_request_payload(history)["input"]
        reasoning_items = [i for i in items if i.get("type") == "reasoning"]
        assert [i["encrypted_content"] for i in reasoning_items] == ["gAAA"]
        assert not any(i.get("id") == "msg_1" for i in items)

    def test_build_openai_llm_chat_completions_unchanged(self, mock_decrypt):
        """Chat Completions keeps its defaults: include would force the Responses
        API, and compatible servers may reject store."""
        llm = build_llm(
            langchain_con=LangChainCon.OPENAI,
            model="glm-4.6",
            base_url="https://api.z.ai/api/paas/v4",
            temperature=None,
            top_k=None,
            top_p=None,
            encrypted_api_key="encrypted-openai-key",
        )

        payload = llm._get_request_payload([HumanMessage("hi")])
        assert "messages" in payload
        assert "store" not in payload
        assert "include" not in payload

    def test_build_openai_llm_missing_api_key(self, mock_chat_openai):
        """Test that ValueError is raised when API key is missing for ChatOpenAI."""
        with pytest.raises(
            ValueError, match="encrypted_api_key is required for ChatOpenAI"
        ):
            build_llm(
                langchain_con=LangChainCon.OPENAI,
                model="gpt-4",
                base_url="https://api.openai.com",
                temperature=0.8,
                top_k=None,
                top_p=0.85,
                encrypted_api_key=None,
            )

    # Tests for ChatGoogleGenerativeAI
    def test_build_google_llm(self, mock_decrypt, mock_chat_google_generative_ai):
        """Test building ChatGoogleGenerativeAI LLM with required API key."""
        mock_instance = MagicMock()
        mock_chat_google_generative_ai.return_value = mock_instance

        result = build_llm(
            langchain_con=LangChainCon.GOOGLE,
            model="gemini-pro",
            base_url="https://api.google.com",
            temperature=0.9,
            top_k=10,
            top_p=0.95,
            encrypted_api_key="encrypted-google-key",
            max_output_tokens=1024,
        )

        assert result == mock_instance
        mock_chat_google_generative_ai.assert_called_once_with(
            api_key="test-api-key",
            model="gemini-pro",
            temperature=0.9,
            top_p=0.95,
            top_k=10,
            max_output_tokens=1024,
        )
        mock_decrypt.assert_called_once_with("encrypted-google-key")

    def test_build_google_llm_missing_api_key(self, mock_chat_google_generative_ai):
        """Test that ValueError is raised when API key is missing for ChatGoogleGenerativeAI."""
        with pytest.raises(
            ValueError, match="encrypted_api_key is required for ChatGoogleGenerativeAI"
        ):
            build_llm(
                langchain_con=LangChainCon.GOOGLE,
                model="gemini-pro",
                base_url="https://api.google.com",
                temperature=0.9,
                top_k=10,
                top_p=0.95,
                encrypted_api_key=None,
            )

    # Tests for ChatOllama
    def test_build_ollama_llm(self, mock_chat_ollama):
        """Test building ChatOllama LLM without API key."""
        mock_instance = MagicMock()
        mock_chat_ollama.return_value = mock_instance

        result = build_llm(
            langchain_con=LangChainCon.OLLAMA,
            model="llama3",
            base_url="http://localhost:11434",
            temperature=0.7,
            top_k=5,
            top_p=0.9,
            encrypted_api_key=None,
            max_output_tokens=1024,
        )

        assert result == mock_instance
        mock_chat_ollama.assert_called_once_with(
            model="llama3",
            base_url="http://localhost:11434",
            temperature=0.7,
            top_p=0.9,
            top_k=5,
            num_predict=1024,
        )
        # decrypt should not be called for Ollama
        with patch("providers.llm.decrypt") as mock_decrypt_check:
            build_llm(
                langchain_con=LangChainCon.OLLAMA,
                model="llama3",
                base_url="http://localhost:11434",
                temperature=0.7,
                top_k=5,
                top_p=0.9,
                encrypted_api_key=None,
            )
            mock_decrypt_check.assert_not_called()

    def test_build_ollama_llm_with_enum(self, mock_chat_ollama):
        """Test building ChatOllama LLM using LangChainCon enum."""
        mock_instance = MagicMock()
        mock_chat_ollama.return_value = mock_instance

        result = build_llm(
            langchain_con=LangChainCon.OLLAMA,
            model="llama3",
            base_url="http://localhost:11434",
            temperature=0.7,
            top_k=5,
            top_p=0.9,
            encrypted_api_key=None,
        )

        assert result == mock_instance
        mock_chat_ollama.assert_called_once()

    def test_build_ollama_llm_with_api_key(self, mock_chat_ollama):
        """Test that ChatOllama works even if API key is provided (it's ignored)."""
        mock_instance = MagicMock()
        mock_chat_ollama.return_value = mock_instance

        result = build_llm(
            langchain_con=LangChainCon.OLLAMA,
            model="llama3",
            base_url="http://localhost:11434",
            temperature=0.7,
            top_k=5,
            top_p=0.9,
            encrypted_api_key="some-key",  # Should be ignored
        )

        assert result == mock_instance
        # Verify encrypted_api_key is not passed to ChatOllama
        call_kwargs = mock_chat_ollama.call_args.kwargs
        assert "api_key" not in call_kwargs

    # Tests for unsupported provider
    def test_build_unsupported_provider(self, mock_log):
        """Test that ValueError is raised for unsupported provider."""
        with pytest.raises(ValueError, match="Unsupported provider: ChatMistral"):
            build_llm(
                langchain_con="ChatMistral",
                model="mistral-large",
                base_url="https://api.mistral.ai",
                temperature=0.7,
                top_k=5,
                top_p=0.9,
                encrypted_api_key="some-key",
            )

        mock_log.warning.assert_called_once()
        call_args = mock_log.warning.call_args[0]
        assert "Unsupported LangChain Chat Model: 'ChatMistral'" in call_args[0]

    # Tests for common kwargs
    def test_common_kwargs_passed_to_all_providers(
        self,
        mock_decrypt,
        mock_chat_anthropic,
        mock_chat_openai,
        mock_chat_google_generative_ai,
        mock_chat_ollama,
    ):
        """Test that model, base_url, temperature, and top_p are passed to all providers (Google ignores base_url)."""
        providers = [
            (LangChainCon.ANTHROPIC, mock_chat_anthropic, "encrypted-key"),
            (LangChainCon.OPENAI, mock_chat_openai, "encrypted-key"),
            (LangChainCon.GOOGLE, mock_chat_google_generative_ai, "encrypted-key"),
            (LangChainCon.OLLAMA, mock_chat_ollama, None),
        ]

        for provider_enum, mock_class, api_key in providers:
            mock_class.reset_mock()
            mock_instance = MagicMock()
            mock_class.return_value = mock_instance

            build_llm(
                langchain_con=provider_enum,
                model="test-model",
                base_url="https://test.com",
                temperature=0.5,
                top_k=10 if provider_enum != LangChainCon.OPENAI else None,
                top_p=0.5,
                encrypted_api_key=api_key,
            )

            mock_class.assert_called_once()
            call_kwargs = mock_class.call_args.kwargs
            assert call_kwargs["model"] == "test-model"
            if provider_enum == LangChainCon.GOOGLE:
                assert "base_url" not in call_kwargs
            else:
                assert call_kwargs["base_url"] == "https://test.com"
            assert call_kwargs["temperature"] == 0.5
            assert call_kwargs["top_p"] == 0.5

    # Tests for None values
    def test_none_values_handled(self, mock_decrypt, mock_chat_anthropic):
        """Test that None values for temperature, top_k, and top_p are handled."""
        mock_instance = MagicMock()
        mock_chat_anthropic.return_value = mock_instance

        result = build_llm(
            langchain_con=LangChainCon.ANTHROPIC,
            model="claude-3-sonnet",
            base_url="https://api.anthropic.com",
            temperature=None,
            top_k=None,
            top_p=None,
            encrypted_api_key="encrypted-key",
        )

        assert result == mock_instance
        call_kwargs = mock_chat_anthropic.call_args.kwargs
        assert call_kwargs["temperature"] is None
        assert call_kwargs["top_p"] is None
        assert call_kwargs["top_k"] is None

    # Tests for logging
    def test_logging_for_each_provider(
        self,
        mock_decrypt,
        mock_chat_anthropic,
        mock_chat_openai,
        mock_chat_google_generative_ai,
        mock_chat_ollama,
        mock_log,
    ):
        """Test that debug logging occurs for each supported provider."""
        providers = [
            (LangChainCon.ANTHROPIC, mock_chat_anthropic, "encrypted-key"),
            (LangChainCon.OPENAI, mock_chat_openai, "encrypted-key"),
            (LangChainCon.GOOGLE, mock_chat_google_generative_ai, "encrypted-key"),
            (LangChainCon.OLLAMA, mock_chat_ollama, None),
        ]

        for provider_enum, mock_class, api_key in providers:
            mock_log.reset_mock()
            mock_class.reset_mock()
            mock_instance = MagicMock()
            mock_class.return_value = mock_instance

            build_llm(
                langchain_con=provider_enum,
                model="test-model",
                base_url="https://test.com",
                temperature=0.5,
                top_k=10,
                top_p=0.5,
                encrypted_api_key=api_key,
            )

            mock_log.debug.assert_called_once()
            call_args = mock_log.debug.call_args[0]
            assert (
                f"Constructing Chat Model for langchain_con: {provider_enum}"
                in call_args[0]
            )
