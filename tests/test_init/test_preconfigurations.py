import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import init.preconfigurations as pre
from database.client import ClientType
from database.models import ProviderModelExistsError
from database.providers import ProviderExistsError, ProviderNotFoundError
from init.preconfigurations import _parse_user_client_type


class TestParseUserClientType:
    def test_defaults_to_user_cli_when_unset(self):
        assert _parse_user_client_type({"client_name": "x"}) is ClientType.USER_CLI

    @pytest.mark.parametrize(
        "client_type", [ClientType.USER_CLI, ClientType.SERVICE_ACCOUNT]
    )
    def test_accepts_user_client_types(self, client_type):
        client = {"client_name": "x", "client_type": client_type.value}
        assert _parse_user_client_type(client) is client_type

    @pytest.mark.parametrize("raw", [ClientType.WEB_APP.value, "User", "bogus"])
    def test_exits_on_non_user_client_type(self, raw):
        with pytest.raises(SystemExit):
            _parse_user_client_type({"client_name": "x", "client_type": raw})


@pytest.fixture
def seed(monkeypatch):
    """Patches file loading and the DB session; returns a function that sets the file data."""
    session = MagicMock()

    @asynccontextmanager
    async def fake_ctx():
        yield session

    monkeypatch.setattr(pre, "get_db_session_ctx", fake_ctx)

    def set_data(data):
        monkeypatch.setattr(pre, "_load_preconfigured_data", lambda filename: data)

    return SimpleNamespace(session=session, set_data=set_data)


PROVIDER = {
    "name": "Anthropic",
    "langchain_con": "ChatAnthropic",
    "base_url": "https://api.anthropic.com",
    "host": None,
    "mac_address": None,
    "internal": False,
    "requires_api_key": True,
}


@pytest.mark.asyncio
class TestCreatePreconfiguredProviders:
    async def test_passes_fixed_id(self, seed, monkeypatch):
        provider_id = uuid.uuid4()
        seed.set_data({"providers": [{"id": str(provider_id), **PROVIDER}]})
        insert = AsyncMock()
        monkeypatch.setattr(pre, "insert_provider_record", insert)

        await pre.create_preconfigured_providers()

        assert insert.await_args.kwargs["id"] == provider_id
        assert insert.await_args.kwargs["name"] == "Anthropic"

    async def test_missing_id_lets_database_generate_one(self, seed, monkeypatch):
        seed.set_data({"providers": [PROVIDER]})
        insert = AsyncMock()
        monkeypatch.setattr(pre, "insert_provider_record", insert)

        await pre.create_preconfigured_providers()

        assert insert.await_args.kwargs["id"] is None

    async def test_invalid_id_is_skipped(self, seed, monkeypatch):
        seed.set_data(
            {"providers": [{"id": "not-a-uuid", **PROVIDER}, {"id": None, **PROVIDER}]}
        )
        insert = AsyncMock()
        monkeypatch.setattr(pre, "insert_provider_record", insert)

        await pre.create_preconfigured_providers()

        insert.assert_awaited_once()

    async def test_existing_provider_is_skipped(self, seed, monkeypatch):
        seed.set_data({"providers": [PROVIDER, {**PROVIDER, "name": "Other"}]})
        insert = AsyncMock(side_effect=[ProviderExistsError("exists"), None])
        monkeypatch.setattr(pre, "insert_provider_record", insert)

        await pre.create_preconfigured_providers()

        assert insert.await_count == 2


@pytest.mark.asyncio
class TestCreatePreconfiguredModels:
    @pytest.fixture
    def db(self, seed, monkeypatch):
        providers = {"Melious": uuid.uuid4(), "Z.ai": uuid.uuid4()}

        async def get_provider(name, session):
            if name not in providers:
                raise ProviderNotFoundError(f"Provider '{name}' does not exist.")
            return SimpleNamespace(id=providers[name], name=name)

        lookup = AsyncMock(side_effect=get_provider)
        insert = AsyncMock()
        monkeypatch.setattr(pre, "get_provider_record_by_name", lookup)
        monkeypatch.setattr(pre, "insert_provider_model", insert)
        return SimpleNamespace(
            providers=providers, lookup=lookup, insert=insert, set_data=seed.set_data
        )

    async def test_inserts_every_model_on_its_provider(self, db):
        db.set_data(
            {
                "chat_completion": {
                    "Melious": {"glm-5.3": {"name": "GLM-5.3"}},
                    "Z.ai": {"glm-5.3": {"name": "GLM-5.3"}},
                },
                "vector_embedding": {"Melious": {"bge-m3": {"name": "BGE M3"}}},
            }
        )

        await pre.create_preconfigured_models()

        inserted = [
            (c.kwargs["provider_id"], c.kwargs["expertise"], c.kwargs["model_id"])
            for c in db.insert.await_args_list
        ]
        assert inserted == [
            (db.providers["Melious"], "chat_completion", "glm-5.3"),
            (db.providers["Z.ai"], "chat_completion", "glm-5.3"),
            (db.providers["Melious"], "vector_embedding", "bge-m3"),
        ]
        assert db.insert.await_args_list[0].kwargs["name"] == "GLM-5.3"

    async def test_looks_up_each_provider_once(self, db):
        db.set_data(
            {
                "chat_completion": {"Melious": {"a": {"name": "A"}}},
                "system_one": {"Melious": {"clef": {"name": "Clef"}}},
            }
        )

        await pre.create_preconfigured_models()

        db.lookup.assert_awaited_once()

    async def test_unknown_provider_is_skipped(self, db):
        db.set_data(
            {
                "chat_completion": {
                    "Grok / xAI": {"grok-4.7": {"name": "Grok 4.7"}},
                    "Melious": {"glm-5.3": {"name": "GLM-5.3"}},
                }
            }
        )

        await pre.create_preconfigured_models()

        assert [c.kwargs["model_id"] for c in db.insert.await_args_list] == ["glm-5.3"]

    async def test_unknown_expertise_is_skipped(self, db):
        db.set_data(
            {
                "image_generation": {"Melious": {"flux-2-dev": {"name": "FLUX.2"}}},
                "chat_completion": {"Melious": {"glm-5.3": {"name": "GLM-5.3"}}},
            }
        )

        await pre.create_preconfigured_models()

        assert [c.kwargs["model_id"] for c in db.insert.await_args_list] == ["glm-5.3"]

    async def test_name_falls_back_to_model_id(self, db):
        db.set_data({"chat_completion": {"Melious": {"glm-5.3": {}}}})

        await pre.create_preconfigured_models()

        assert db.insert.await_args.kwargs["name"] == "glm-5.3"

    async def test_existing_model_is_skipped(self, db):
        db.insert.side_effect = [ProviderModelExistsError("exists"), None]
        db.set_data(
            {"chat_completion": {"Melious": {"a": {"name": "A"}, "b": {"name": "B"}}}}
        )

        await pre.create_preconfigured_models()

        assert db.insert.await_count == 2

    async def test_reads_init_provider_models_file(self, seed, monkeypatch):
        load = MagicMock(return_value={})
        monkeypatch.setattr(pre, "_load_preconfigured_data", load)

        await pre.create_preconfigured_models()

        load.assert_called_once_with(filename="init_provider_models.json")
