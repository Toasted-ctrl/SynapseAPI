import uuid
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, status
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.admin.provider_keys import _provider_lookup as lookup
from api.v1.admin.provider_keys import v1_add_provider_key as add_endpoint
from api.v1.admin.provider_keys import (
    v1_deactivate_provider_keys as deactivate_endpoint,
)
from api.v1.admin.provider_keys import v1_get_provider_keys as get_endpoint
from api.v1.admin.provider_keys import v1_rotate_provider_key as rotate_endpoint
from api.v1.admin.provider_keys.models import (
    ProviderKeyCreate,
    ProviderKeyDeactivationCreate,
    ProviderKeyUpdate,
)
from auth.admin import UserAdminRecord
from database.provider_configurations import (
    ProviderKeyConfiguration,
    ProviderKeyRegistry,
)
from database.provider_keys import (
    AIProviderKeyConflictError,
    AIProviderKeyDeactivationError,
    AIProviderKeyDeactivationRecord,
    AIProviderKeyNotFoundError,
    AIProviderKeyRecord,
)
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
    mock = AsyncMock(return_value=ProviderKeyRegistry(providers=providers))
    # The GET endpoint reads the registry itself; add and rotate read it through
    # the shared Provider lookup.
    monkeypatch.setattr(get_endpoint, "select_all_provider_configurations", mock)
    monkeypatch.setattr(lookup, "select_all_provider_configurations", mock)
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
    monkeypatch.setattr(add_endpoint, "insert_provider_key_by_provider_id", mock)
    return mock


@pytest.fixture
def rotate_key(monkeypatch):
    def _record(provider_id, **_):
        return AIProviderKeyRecord(
            provider_id=provider_id,
            api_key_short="sk-rotated",
            expires_at=NOW + timedelta(days=30),
            created_at=NOW,
        )

    mock = AsyncMock(side_effect=_record)
    monkeypatch.setattr(
        rotate_endpoint, "insert_rotated_provider_key_by_provider_id", mock
    )
    return mock


@pytest.fixture
def deactivate_keys(monkeypatch):
    def _record(provider_id, **_):
        return AIProviderKeyDeactivationRecord(
            provider_id=provider_id, deactivated_count=1, deactivated_at=NOW
        )

    mock = AsyncMock(side_effect=_record)
    monkeypatch.setattr(
        deactivate_endpoint, "update_deactivate_provider_keys_by_provider_id", mock
    )
    return mock


@pytest.fixture(autouse=True)
def clear_cache(monkeypatch):
    mock = AsyncMock()
    monkeypatch.setattr(add_endpoint, "clear_providers_cache", mock)
    monkeypatch.setattr(rotate_endpoint, "clear_providers_cache", mock)
    monkeypatch.setattr(deactivate_endpoint, "clear_providers_cache", mock)
    return mock


@pytest.mark.asyncio
class TestAdminGetProviderKeys:
    async def test_lists_every_provider_with_key_status(self, session, registry):
        result = await get_endpoint.admin_get_provider_keys(session=session)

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
        result = await get_endpoint.admin_get_provider_keys(session=session)

        assert "enc:secret" not in result.model_dump_json()

    async def test_includes_inactive_providers(self, session, registry):
        await get_endpoint.admin_get_provider_keys(session=session)

        get_endpoint.select_all_provider_configurations.assert_awaited_once_with(
            session=session, include_inactive=True
        )


@pytest.mark.asyncio
class TestAdminAddProviderKey:
    async def test_adds_key_and_returns_record(self, session, registry, insert_key):
        openai = registry["OpenAI"]
        payload = ProviderKeyCreate(
            provider_id=openai.id, api_key="sk-abcdefghijk", expiry_days=60
        )

        result = await add_endpoint.admin_add_provider_key(
            payload=payload, session=session, admin=ADMIN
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
        payload = ProviderKeyCreate(
            provider_id=registry["OpenAI"].id, api_key="sk-abcdefghijk"
        )

        await add_endpoint.admin_add_provider_key(
            payload=payload, session=session, admin=ADMIN
        )

        clear_cache.assert_awaited_once_with()

    async def test_includes_inactive_providers(self, session, registry, insert_key):
        payload = ProviderKeyCreate(
            provider_id=registry["OpenAI"].id, api_key="sk-abcdefghijk"
        )

        await add_endpoint.admin_add_provider_key(
            payload=payload, session=session, admin=ADMIN
        )

        lookup.select_all_provider_configurations.assert_awaited_once_with(
            session=session, include_inactive=True
        )

    async def test_unknown_provider_is_404(self, session, registry, insert_key):
        payload = ProviderKeyCreate(provider_id=uuid.uuid4(), api_key="sk-abcdefghijk")

        with pytest.raises(HTTPException) as exc:
            await add_endpoint.admin_add_provider_key(
                payload=payload, session=session, admin=ADMIN
            )

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        insert_key.assert_not_awaited()

    async def test_provider_deleted_before_insert_is_404(
        self, session, registry, insert_key, clear_cache
    ):
        provider_id = registry["OpenAI"].id
        insert_key.side_effect = ProviderNotFoundError(provider_id=provider_id)
        payload = ProviderKeyCreate(provider_id=provider_id, api_key="sk-abcdefghijk")

        with pytest.raises(HTTPException) as exc:
            await add_endpoint.admin_add_provider_key(
                payload=payload, session=session, admin=ADMIN
            )

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        clear_cache.assert_not_called()

    async def test_provider_without_key_requirement_is_400(
        self, session, registry, insert_key
    ):
        payload = ProviderKeyCreate(
            provider_id=registry["Ollama"].id, api_key="sk-abcdefghijk"
        )

        with pytest.raises(HTTPException) as exc:
            await add_endpoint.admin_add_provider_key(
                payload=payload, session=session, admin=ADMIN
            )

        assert exc.value.status_code == status.HTTP_400_BAD_REQUEST
        insert_key.assert_not_awaited()

    async def test_existing_unexpired_key_is_409(
        self, session, registry, insert_key, clear_cache
    ):
        provider_id = registry["Anthropic"].id
        insert_key.side_effect = AIProviderKeyConflictError(provider_id=provider_id)
        payload = ProviderKeyCreate(provider_id=provider_id, api_key="sk-abcdefghijk")

        with pytest.raises(HTTPException) as exc:
            await add_endpoint.admin_add_provider_key(
                payload=payload, session=session, admin=ADMIN
            )

        assert exc.value.status_code == status.HTTP_409_CONFLICT
        assert exc.value.detail == (
            f"Provider {provider_id} already has an unexpired API key"
        )
        clear_cache.assert_not_called()


class TestProviderKeyCreate:
    def test_expiry_defaults_to_30_days(self):
        payload = ProviderKeyCreate(provider_id=uuid.uuid4(), api_key="sk-abcdefghijk")

        assert payload.expiry_days == 30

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


class TestProviderKeyUpdate:
    def test_expiry_defaults_to_30_days(self):
        assert ProviderKeyUpdate(api_key="sk-abcdefghijk").expiry_days == 30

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
        data = {"api_key": "sk-abcdefghijk"} | overrides

        with pytest.raises(ValidationError):
            ProviderKeyUpdate(**data)

    def test_has_no_provider_id(self):
        # The Provider is given in the path.
        assert "provider_id" not in ProviderKeyUpdate.model_fields


class TestRoutes:
    @pytest.mark.parametrize(
        ("method", "path"),
        [
            ("GET", "/admin/provider-keys"),
            ("POST", "/admin/provider-keys"),
            ("PUT", "/admin/provider-keys/rotate/{provider_id}"),
            ("POST", "/admin/provider-keys/deactivate"),
        ],
    )
    def test_key_routes_have_their_own_tag(self, method, path):
        routes = [
            r
            for m in (get_endpoint, add_endpoint, rotate_endpoint, deactivate_endpoint)
            for r in m.router.routes
        ]
        [route] = [r for r in routes if r.path == path and method in r.methods]

        assert route.tags == ["Admin / Provider Keys"]


@pytest.mark.asyncio
class TestAdminRotateProviderKey:
    @staticmethod
    async def _rotate(session, provider_id, **fields):
        payload = ProviderKeyUpdate(**({"api_key": "sk-newkey12345"} | fields))
        return await rotate_endpoint.admin_rotate_provider_key(
            provider_id=provider_id, payload=payload, session=session, admin=ADMIN
        )

    async def test_rotates_key_and_returns_record(self, session, registry, rotate_key):
        anthropic = registry["Anthropic"]

        result = await self._rotate(session, anthropic.id, expiry_days=60)

        rotate_key.assert_awaited_once_with(
            session=session,
            provider_id=anthropic.id,
            updated_by=ADMIN.id,
            new_api_key="sk-newkey12345",
            expiry_days=60,
        )
        assert result.provider_id == anthropic.id
        assert result.provider_name == "Anthropic"
        assert result.api_key_short == "sk-rotated"
        assert result.expires_at == NOW + timedelta(days=30)
        assert result.created_at == NOW

    async def test_clears_cache(self, session, registry, rotate_key, clear_cache):
        await self._rotate(session, registry["Anthropic"].id)

        clear_cache.assert_awaited_once_with()

    async def test_includes_inactive_providers(self, session, registry, rotate_key):
        await self._rotate(session, registry["Anthropic"].id)

        lookup.select_all_provider_configurations.assert_awaited_once_with(
            session=session, include_inactive=True
        )

    async def test_unknown_provider_is_404(self, session, registry, rotate_key):
        with pytest.raises(HTTPException) as exc:
            await self._rotate(session, uuid.uuid4())

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        rotate_key.assert_not_awaited()

    async def test_provider_deleted_before_rotating_is_404(
        self, session, registry, rotate_key, clear_cache
    ):
        provider_id = registry["Anthropic"].id
        rotate_key.side_effect = ProviderNotFoundError(provider_id=provider_id)

        with pytest.raises(HTTPException) as exc:
            await self._rotate(session, provider_id)

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        assert str(provider_id) in exc.value.detail
        clear_cache.assert_not_called()

    async def test_provider_without_key_requirement_is_400(
        self, session, registry, rotate_key
    ):
        with pytest.raises(HTTPException) as exc:
            await self._rotate(session, registry["Ollama"].id)

        assert exc.value.status_code == status.HTTP_400_BAD_REQUEST
        rotate_key.assert_not_awaited()

    async def test_no_unexpired_key_is_409(
        self, session, registry, rotate_key, clear_cache
    ):
        provider_id = registry["OpenAI"].id
        rotate_key.side_effect = AIProviderKeyNotFoundError(provider_id=provider_id)

        with pytest.raises(HTTPException) as exc:
            await self._rotate(session, provider_id)

        assert exc.value.status_code == status.HTTP_409_CONFLICT
        assert "POST /admin/provider-keys" in exc.value.detail
        clear_cache.assert_not_called()

    async def test_key_deleted_while_rotating_is_409(
        self, session, registry, rotate_key, clear_cache
    ):
        rotate_key.side_effect = AIProviderKeyDeactivationError(
            provider_key_id=uuid.uuid4()
        )

        with pytest.raises(HTTPException) as exc:
            await self._rotate(session, registry["Anthropic"].id)

        assert exc.value.status_code == status.HTTP_409_CONFLICT
        assert "Try again" in exc.value.detail
        clear_cache.assert_not_called()


@pytest.mark.asyncio
class TestAdminDeactivateProviderKeys:
    async def test_deactivates_keys_and_returns_result(
        self, session, registry, deactivate_keys
    ):
        anthropic = registry["Anthropic"]
        payload = ProviderKeyDeactivationCreate(provider_id=anthropic.id)

        result = await deactivate_endpoint.admin_deactivate_provider_keys(
            payload=payload, session=session, admin=ADMIN
        )

        deactivate_keys.assert_awaited_once_with(
            session=session, provider_id=anthropic.id, updated_by=ADMIN.id
        )
        assert result.provider_id == anthropic.id
        assert result.provider_name == "Anthropic"
        assert result.deactivated_count == 1
        assert result.deactivated_at == NOW

    async def test_clears_cache(self, session, registry, deactivate_keys, clear_cache):
        payload = ProviderKeyDeactivationCreate(provider_id=registry["Anthropic"].id)

        await deactivate_endpoint.admin_deactivate_provider_keys(
            payload=payload, session=session, admin=ADMIN
        )

        clear_cache.assert_awaited_once_with()

    async def test_unknown_provider_is_404(self, session, registry, deactivate_keys):
        payload = ProviderKeyDeactivationCreate(provider_id=uuid.uuid4())

        with pytest.raises(HTTPException) as exc:
            await deactivate_endpoint.admin_deactivate_provider_keys(
                payload=payload, session=session, admin=ADMIN
            )

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        deactivate_keys.assert_not_awaited()

    async def test_provider_deleted_before_deactivating_is_404(
        self, session, registry, deactivate_keys, clear_cache
    ):
        provider_id = registry["Anthropic"].id
        deactivate_keys.side_effect = ProviderNotFoundError(provider_id=provider_id)
        payload = ProviderKeyDeactivationCreate(provider_id=provider_id)

        with pytest.raises(HTTPException) as exc:
            await deactivate_endpoint.admin_deactivate_provider_keys(
                payload=payload, session=session, admin=ADMIN
            )

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        clear_cache.assert_not_called()

    async def test_provider_without_key_requirement_is_400(
        self, session, registry, deactivate_keys
    ):
        payload = ProviderKeyDeactivationCreate(provider_id=registry["Ollama"].id)

        with pytest.raises(HTTPException) as exc:
            await deactivate_endpoint.admin_deactivate_provider_keys(
                payload=payload, session=session, admin=ADMIN
            )

        assert exc.value.status_code == status.HTTP_400_BAD_REQUEST
        deactivate_keys.assert_not_awaited()

    async def test_no_unexpired_key_is_409(
        self, session, registry, deactivate_keys, clear_cache
    ):
        provider_id = registry["OpenAI"].id
        deactivate_keys.side_effect = AIProviderKeyNotFoundError(
            provider_id=provider_id
        )
        payload = ProviderKeyDeactivationCreate(provider_id=provider_id)

        with pytest.raises(HTTPException) as exc:
            await deactivate_endpoint.admin_deactivate_provider_keys(
                payload=payload, session=session, admin=ADMIN
            )

        assert exc.value.status_code == status.HTTP_409_CONFLICT
        assert "no unexpired API key to deactivate" in exc.value.detail
        clear_cache.assert_not_called()

    async def test_key_deleted_while_deactivating_is_409(
        self, session, registry, deactivate_keys, clear_cache
    ):
        deactivate_keys.side_effect = AIProviderKeyDeactivationError(
            provider_key_id=uuid.uuid4()
        )
        payload = ProviderKeyDeactivationCreate(provider_id=registry["Anthropic"].id)

        with pytest.raises(HTTPException) as exc:
            await deactivate_endpoint.admin_deactivate_provider_keys(
                payload=payload, session=session, admin=ADMIN
            )

        assert exc.value.status_code == status.HTTP_409_CONFLICT
        assert "Try again" in exc.value.detail
        clear_cache.assert_not_called()
