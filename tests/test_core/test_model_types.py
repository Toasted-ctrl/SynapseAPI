from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from cachetools import TTLCache

from core.model_types import (
    ModelConfig,
    ModelType,
    empty_models_by_expertise,
    filter_models_by_expertise,
)

pytestmark = pytest.mark.asyncio

MODELS = {
    "Melious": {
        "chat_completion": {"glm-5.3": "GLM-5.3", "gpt-oss-120b": "GPT-OSS 120B"},
        "vector_embedding": {"bge-m3": "BGE M3"},
        "system_one": {"clef": "Clef"},
    },
    "Z.ai": {"chat_completion": {"glm-5.3": "GLM-5.3", "glm-5.4": "GLM-5.4"}},
}


@pytest.fixture
def db(monkeypatch):
    """Patches the DB layer; returns (session, select_active_models_for_provider mock)."""
    session = MagicMock()

    @asynccontextmanager
    async def fake_ctx():
        yield session

    get_models = AsyncMock(
        side_effect=lambda session, provider_name: dict(MODELS.get(provider_name, {}))
    )
    monkeypatch.setattr("core.model_types.get_db_session_ctx", fake_ctx)
    monkeypatch.setattr(
        "core.model_types.select_active_models_for_provider", get_models
    )
    return session, get_models


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TestFilterModelsByExpertise:
    async def test_keeps_only_allowed_models_per_expertise(self):
        result = filter_models_by_expertise(
            available=["glm-5.3", "bge-m3", "not-allowed"],
            allowed=MODELS["Melious"],
        )

        assert result == {
            "chat_completion": ["glm-5.3"],
            "vector_embedding": ["bge-m3"],
            "translation": [],
            "system_one": [],
        }

    async def test_accepts_a_generator(self):
        result = filter_models_by_expertise(
            available=(m for m in ["clef", "glm-5.3"]), allowed=MODELS["Melious"]
        )

        assert result["chat_completion"] == ["glm-5.3"]
        assert result["system_one"] == ["clef"]

    async def test_empty_models_has_every_expertise(self):
        assert empty_models_by_expertise() == {t.value: [] for t in ModelType}


class TestModelConfig:
    async def test_provider_models_returns_active_models_of_provider(self, db):
        session, get_models = db

        result = await ModelConfig().provider_models("Melious")

        assert result == MODELS["Melious"]
        get_models.assert_awaited_once_with(session=session, provider_name="Melious")

    async def test_models_returns_single_expertise(self, db):
        mc = ModelConfig()

        assert await mc.models("Melious", ModelType.VECTOR_EMBEDDING) == ["bge-m3"]
        assert await mc.models("Melious", ModelType.TRANSLATION) == []

    async def test_same_model_can_differ_per_provider(self, db):
        mc = ModelConfig()

        assert "gpt-oss-120b" in await mc.models("Melious", ModelType.CHAT_COMPLETION)
        assert "gpt-oss-120b" not in await mc.models("Z.ai", ModelType.CHAT_COMPLETION)

    async def test_unknown_provider_has_no_models(self, db):
        assert await ModelConfig().models("Unknown", ModelType.CHAT_COMPLETION) == []

    async def test_second_call_is_served_from_cache(self, db):
        _, get_models = db
        mc = ModelConfig()

        await mc.models("Melious", ModelType.CHAT_COMPLETION)
        await mc.models("Melious", ModelType.VECTOR_EMBEDDING)

        get_models.assert_awaited_once()

    async def test_each_provider_is_cached_separately(self, db):
        _, get_models = db
        mc = ModelConfig()

        for _ in range(2):
            await mc.provider_models("Melious")
            await mc.provider_models("Z.ai")

        assert [c.kwargs["provider_name"] for c in get_models.await_args_list] == [
            "Melious",
            "Z.ai",
        ]

    async def test_refetches_after_ttl_expires(self, db):
        _, get_models = db
        clock = FakeClock()
        mc = ModelConfig()
        mc._cache = TTLCache(maxsize=50, ttl=600, timer=clock)

        await mc.provider_models("Melious")
        clock.now = 599
        await mc.provider_models("Melious")
        assert get_models.await_count == 1

        clock.now = 601
        await mc.provider_models("Melious")
        assert get_models.await_count == 2

    async def test_default_ttl_is_ten_minutes(self):
        assert ModelConfig()._cache.ttl == 600

    async def test_empty_result_is_not_cached(self, db):
        _, get_models = db
        mc = ModelConfig()

        assert await mc.provider_models("Unknown") == {}
        assert await mc.provider_models("Unknown") == {}
        assert get_models.await_count == 2

    async def test_failure_is_not_cached(self, db):
        _, get_models = db
        get_models.side_effect = [
            RuntimeError("db down"),
            {"chat_completion": {"x": "X"}},
        ]
        mc = ModelConfig()

        with pytest.raises(RuntimeError, match="db down"):
            await mc.provider_models("Melious")

        assert await mc.provider_models("Melious") == {"chat_completion": {"x": "X"}}

    async def test_instances_do_not_share_cache(self, db):
        _, get_models = db

        await ModelConfig().provider_models("Melious")
        await ModelConfig().provider_models("Melious")

        assert get_models.await_count == 2

    async def test_invalidate_refetches_only_that_provider(self, db):
        _, get_models = db
        mc = ModelConfig()

        await mc.provider_models("Melious")
        await mc.provider_models("Z.ai")
        mc.invalidate("Melious")
        await mc.provider_models("Melious")
        await mc.provider_models("Z.ai")

        assert get_models.await_count == 3

    async def test_invalidate_without_provider_clears_everything(self, db):
        _, get_models = db
        mc = ModelConfig()

        await mc.provider_models("Melious")
        await mc.provider_models("Z.ai")
        mc.invalidate()
        await mc.provider_models("Melious")
        await mc.provider_models("Z.ai")

        assert get_models.await_count == 4

    async def test_invalidate_uncached_provider_is_a_no_op(self):
        ModelConfig().invalidate("Melious")
