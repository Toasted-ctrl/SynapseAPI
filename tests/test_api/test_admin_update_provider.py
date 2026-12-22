import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, status
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.admin.providers import v1_update_provider as endpoint
from api.v1.admin.providers.models import ProviderRead, ProviderUpdate
from auth.admin import UserAdminRecord
from database.provider_records import (
    ProviderConflictError,
    ProviderNotFoundError,
    ProviderRecord,
)
from providers.dataclasses import LangChainCon

ADMIN = UserAdminRecord(id=uuid.uuid4(), is_super_admin=False)
PROVIDER_ID = uuid.uuid4()
RECORD = ProviderRecord(
    id=PROVIDER_ID,
    name="OpenAI",
    base_url="https://api.openai.example/v1",
    internal=False,
    requires_api_key=True,
    langchain_con=LangChainCon.OPENAI,
    use_responses_api=True,
    is_active=False,
)


@pytest.fixture
def session():
    return MagicMock(spec=AsyncSession)


@pytest.fixture
def update(monkeypatch):
    mock = AsyncMock(return_value=RECORD)
    monkeypatch.setattr(endpoint, "update_provider_record", mock)
    return mock


@pytest.fixture
def invalidate(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(endpoint.model_config, "invalidate", mock)
    return mock


@pytest.fixture(autouse=True)
def clear_cache(monkeypatch):
    mock = AsyncMock()
    monkeypatch.setattr(endpoint, "clear_providers_cache", mock)
    return mock


@pytest.mark.asyncio
class TestAdminUpdateProvider:
    async def test_passes_fields_and_admin_and_returns_provider(
        self, session, update, invalidate
    ):
        payload = ProviderUpdate(
            base_url="https://api.openai.example/v1",
            use_responses_api=True,
            is_active=False,
        )

        result = await endpoint.admin_update_provider(
            provider_id=PROVIDER_ID, payload=payload, session=session, admin=ADMIN
        )

        update.assert_awaited_once_with(
            session=session,
            id=PROVIDER_ID,
            base_url="https://api.openai.example/v1",
            use_responses_api=True,
            is_active=False,
            updated_by=ADMIN.id,
        )
        assert isinstance(result, ProviderRead)
        assert result.id == PROVIDER_ID
        assert result.base_url == "https://api.openai.example/v1"
        assert result.use_responses_api is True
        assert result.is_active is False

    async def test_omitted_fields_are_passed_as_none(self, session, update, invalidate):
        await endpoint.admin_update_provider(
            provider_id=PROVIDER_ID,
            payload=ProviderUpdate(is_active=False),
            session=session,
            admin=ADMIN,
        )

        kwargs = update.await_args.kwargs
        assert kwargs["is_active"] is False
        assert kwargs["base_url"] is None
        assert kwargs["use_responses_api"] is None

    async def test_invalidates_cached_models_of_provider(
        self, session, update, invalidate
    ):
        await endpoint.admin_update_provider(
            provider_id=PROVIDER_ID,
            payload=ProviderUpdate(is_active=False),
            session=session,
            admin=ADMIN,
        )

        invalidate.assert_called_once_with("OpenAI")

    async def test_clears_cache_before_invalidating_models(
        self, session, update, invalidate, clear_cache
    ):
        order = MagicMock()
        clear_cache.side_effect = lambda **_: order.clear_cache()
        invalidate.side_effect = lambda *_: order.invalidate()

        await endpoint.admin_update_provider(
            provider_id=PROVIDER_ID,
            payload=ProviderUpdate(is_active=False),
            session=session,
            admin=ADMIN,
        )

        clear_cache.assert_awaited_once_with()
        assert [c[0] for c in order.mock_calls] == ["clear_cache", "invalidate"]

    async def test_returns_404_when_provider_missing(
        self, session, update, invalidate, clear_cache
    ):
        update.side_effect = ProviderNotFoundError(provider_id=PROVIDER_ID)

        with pytest.raises(HTTPException) as exc:
            await endpoint.admin_update_provider(
                provider_id=PROVIDER_ID,
                payload=ProviderUpdate(is_active=False),
                session=session,
                admin=ADMIN,
            )

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        assert str(PROVIDER_ID) in exc.value.detail
        invalidate.assert_not_called()
        clear_cache.assert_not_called()

    async def test_returns_409_when_base_url_taken(
        self, session, update, invalidate, clear_cache
    ):
        update.side_effect = ProviderConflictError(base_url="http://taken.example")

        with pytest.raises(HTTPException) as exc:
            await endpoint.admin_update_provider(
                provider_id=PROVIDER_ID,
                payload=ProviderUpdate(base_url="http://taken.example"),
                session=session,
                admin=ADMIN,
            )

        assert exc.value.status_code == status.HTTP_409_CONFLICT
        assert "base URL 'http://taken.example'" in exc.value.detail
        invalidate.assert_not_called()
        clear_cache.assert_not_called()


class TestProviderUpdate:
    def test_all_fields_optional(self):
        payload = ProviderUpdate()

        assert payload.base_url is None
        assert payload.use_responses_api is None
        assert payload.is_active is None

    @pytest.mark.parametrize("base_url", ["", "x" * 101])
    def test_rejects_invalid_base_url_length(self, base_url):
        with pytest.raises(ValidationError):
            ProviderUpdate(base_url=base_url)
