from collections.abc import Container, Iterable, Mapping
from enum import StrEnum

from cachetools import TTLCache

from database.provider_models import select_active_models_for_provider
from database.session import get_db_session_ctx


class ModelType(StrEnum):
    """Model expertise categories, as stored in the `provider_models` table."""

    CHAT_COMPLETION = "chat_completion"
    VECTOR_EMBEDDING = "vector_embedding"
    TRANSLATION = "translation"
    SYSTEM_ONE = "system_one"


def empty_models_by_expertise() -> dict[str, list[str]]:
    """Returns an empty model list for every expertise."""
    return {t.value: [] for t in ModelType}


def filter_models_by_expertise(
    available: Iterable[str], allowed: Mapping[str, Container[str]]
) -> dict[str, list[str]]:
    """Splits the model IDs a Provider reports as available into the expertise they are
    allowed for. Models that are not allowed on the Provider are dropped."""
    available = list(available)
    return {
        t.value: [m for m in available if m in allowed.get(t.value, [])]
        for t in ModelType
    }


class ModelConfig:
    """Cached lookup of which models are active on which Provider.

    The cache is keyed by Provider name and holds that Provider's active models,
    grouped by expertise as model_id -> human friendly name."""

    def __init__(self) -> None:
        self._cache: TTLCache[str, dict[str, dict[str, str]]] = TTLCache(
            maxsize=50, ttl=600
        )

    async def provider_models(self, provider: str) -> dict[str, dict[str, str]]:
        """Returns the active models of a Provider, grouped by expertise,
        as model_id -> name."""
        if provider in self._cache:
            return self._cache[provider]

        async with get_db_session_ctx() as session:
            models = await select_active_models_for_provider(
                session=session, provider_name=provider
            )

        # Not cached when empty, so newly seeded models are picked up immediately.
        if models:
            self._cache[provider] = models
        return models

    async def models(self, provider: str, expertise: ModelType) -> list[str]:
        """Returns the active model IDs of a Provider for a single expertise."""
        return list((await self.provider_models(provider)).get(expertise, {}))

    def invalidate(self, provider: str | None = None) -> None:
        """Drops the cached models of one Provider, or of all Providers when None,
        in this process."""
        if provider is None:
            self._cache.clear()
        else:
            self._cache.pop(provider, None)


model_config = ModelConfig()
