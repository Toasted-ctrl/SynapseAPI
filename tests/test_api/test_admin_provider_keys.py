import uuid
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, status
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.admin.providers import v1_provider_keys as endpoint
from api.v1.admin.providers.models import ProviderKeyCreate
from auth.admin import UserAdminRecord
from database.provider_configurations import (
    ProviderKeyConfiguration,
    ProviderKeyRegistry,
)
from database.provider_keys import AIProviderKeyConflictError, AIProviderKeyRecord
from database.provider_records import ProviderNotFoundError
from providers.dataclasses import LangChainCon

ADMIN = UserAdminRecord(id=uuid.uuid4(), is_super_admin=False)
NOW = datetime(2026, 12, 12, 12, 0)
LC = next(iter(LangChainCon))


def config(name, requires_api_key=True, key=False) -> ProviderKeyConfiguration:
    return ProviderKeyConfiguration(
        id=uuid.uuid4(),
        name=name,
        base_url=f"https://{name.lower()}.example",
        langchain_con=LC,
        internal=False,
        requires_api_key=requires_api_key,
        api_key_configured=requires_api_key and key,
        encrypted_api_key="enc:secret" if key else None,
        api_key_short="sk-1234567" if key else None,
        api_key_id=uuid.uuid4() if key else None,
        api_key_expiry_date=NOW + timedelta(days=10) if key else None,
    )


@pytest.fixture
def session():
    return MagicMock(spec=AsyncSession)


@pytest.fixture
def registry(monkeypatch):
    providers = [
        config("Anthropic", key=True),
        config("OpenAI"),
        config("Ollama", requires_api_key=False),
    ]
    monkeypatch.setattr(
        endpoint,
        "select_all_provider_configurations",
        AsyncMock(return_value=ProviderKeyRegistry(providers=providers)),
    )
    return {p.name: p for p in providers}


@pytest.fixture
def insert_key(monkeypatch):
    def _record(provider_id, **_):
        return AIProviderKeyRecord(
            provider_id=provider_id,
            api_key_short="sk-abcdefg",
            expires_at=NOW + timedelta(days=30),
            created_at=NOW,
        )

    mock = AsyncMock(side_effect=_record)
    monkeypatch.setattr(endpoint, "insert_provider_key_by_provider_id", mock)
    return mock


@pytest.fixture(autouse=True)
def clear_cache(monkeypatch):
    mock = AsyncMock()
    monkeypatch.setattr(endpoint, "clear_providers_cache", mock)
    return mock


@pytest.mark.asyncio
class TestAdminGetProviderKeys:
    async def test_lists_every_provider_with_key_status(self, session, registry):
        result = await endpoint.admin_get_provider_keys(session=session)

        by_name = {p.provider_name: p for p in result.providers}
        assert set(by_name) == {"Anthropic", "OpenAI", "Ollama"}

        anthropic = by_name["Anthropic"]
        assert anthropic.api_key_configured is True
        assert anthropic.api_key_id == registry["Anthropic"].api_key_id
        assert anthropic.api_key_short == "sk-1234567"
        assert anthropic.expires_at == registry["Anthropic"].api_key_expiry_date

        assert by_name["OpenAI"].api_key_configured is False
        assert by_name["OpenAI"].api_key_id is None
        assert by_name["Ollama"].requires_api_key is False

    async def test_never_exposes_encrypted_key(self, session, registry):
        result = await endpoint.admin_get_provider_keys(session=session)

        assert "enc:secret" not in result.model_dump_json()

    async def test_includes_inactive_providers(self, session, registry):
        await endpoint.admin_get_provider_keys(session=session)

        endpoint.select_all_provider_configurations.assert_awaited_once_with(
            session=session, include_inactive=True
        )


@pytest.mark.asyncio
class TestAdminAddProviderKey:
    async def test_adds_key_and_returns_record(self, session, registry, insert_key):
        openai = registry["OpenAI"]
        body = ProviderKeyCreate(
            provider_id=openai.id, api_key="sk-abcdefghijk", expiry_days=60
        )

        result = await endpoint.admin_add_provider_key(
            key=body, session=session, admin=ADMIN
        )

        insert_key.assert_awaited_once_with(
            session=session,
            provider_id=openai.id,
            api_key="sk-abcdefghijk",
            expiry_days=60,
            created_by=ADMIN.id,
        )
        assert result.provider_id == openai.id
        assert result.provider_name == "OpenAI"
        assert result.api_key_short == "sk-abcdefg"
        assert result.created_at == NOW

    async def test_clears_cache(self, session, registry, insert_key, clear_cache):
        body = ProviderKeyCreate(
            provider_id=registry["OpenAI"].id, api_key="sk-abcdefghijk"
        )

        await endpoint.admin_add_provider_key(key=body, session=session, admin=ADMIN)

        clear_cache.assert_awaited_once_with()

    async def test_includes_inactive_providers(self, session, registry, insert_key):
        body = ProviderKeyCreate(
            provider_id=registry["OpenAI"].id, api_key="sk-abcdefghijk"
        )

        await endpoint.admin_add_provider_key(key=body, session=session, admin=ADMIN)

        endpoint.select_all_provider_configurations.assert_awaited_once_with(
            session=session, include_inactive=True
        )

    async def test_unknown_provider_is_404(self, session, registry, insert_key):
        body = ProviderKeyCreate(provider_id=uuid.uuid4(), api_key="sk-abcdefghijk")

        with pytest.raises(HTTPException) as exc:
            await endpoint.admin_add_provider_key(
                key=body, session=session, admin=ADMIN
            )

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        insert_key.assert_not_awaited()

    async def test_provider_deleted_before_insert_is_404(
        self, session, registry, insert_key, clear_cache
    ):
        provider_id = registry["OpenAI"].id
        insert_key.side_effect = ProviderNotFoundError(provider_id=provider_id)
        body = ProviderKeyCreate(provider_id=provider_id, api_key="sk-abcdefghijk")

        with pytest.raises(HTTPException) as exc:
            await endpoint.admin_add_provider_key(
                key=body, session=session, admin=ADMIN
            )

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        clear_cache.assert_not_called()

    async def test_provider_without_key_requirement_is_400(
        self, session, registry, insert_key
    ):
        body = ProviderKeyCreate(
            provider_id=registry["Ollama"].id, api_key="sk-abcdefghijk"
        )

        with pytest.raises(HTTPException) as exc:
            await endpoint.admin_add_provider_key(
                key=body, session=session, admin=ADMIN
            )

        assert exc.value.status_code == status.HTTP_400_BAD_REQUEST
        insert_key.assert_not_awaited()

    async def test_existing_unexpired_key_is_409(
        self, session, registry, insert_key, clear_cache
    ):
        provider_id = registry["Anthropic"].id
        insert_key.side_effect = AIProviderKeyConflictError(provider_id=provider_id)
        body = ProviderKeyCreate(provider_id=provider_id, api_key="sk-abcdefghijk")

        with pytest.raises(HTTPException) as exc:
            await endpoint.admin_add_provider_key(
                key=body, session=session, admin=ADMIN
            )

        assert exc.value.status_code == status.HTTP_409_CONFLICT
        assert exc.value.detail == (
            f"Provider {provider_id} already has an unexpired API key"
        )
        clear_cache.assert_not_called()


class TestProviderKeyCreate:
    def test_expiry_defaults_to_30_days(self):
        body = ProviderKeyCreate(provider_id=uuid.uuid4(), api_key="sk-abcdefghijk")

        assert body.expiry_days == 30

    @pytest.mark.parametrize(
        "overrides",
        [
            {"api_key": "short"},
            {"api_key": "x" * 301},
            {"expiry_days": 0},
            {"expiry_days": 366},
        ],
    )
    def test_rejects_invalid_input(self, overrides):
        data = {"provider_id": uuid.uuid4(), "api_key": "sk-abcdefghijk"} | overrides

        with pytest.raises(ValidationError):
            ProviderKeyCreate(**data)
