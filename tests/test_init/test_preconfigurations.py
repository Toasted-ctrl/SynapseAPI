import uuid
from contextlib import asynccontextmanager
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import init.preconfigurations as pre
from database.client import ClientConflictError, ClientType
from database.model_sampling import ModelSamplingRecordConflictError
from database.provider_model_pricing import ModelPricingConflictError
from database.provider_models import ProviderModelConflictError
from database.provider_records import ProviderConflictError, ProviderNotFoundError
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
        insert = AsyncMock(
            side_effect=[
                ProviderConflictError(
                    name=PROVIDER["name"],
                    base_url=PROVIDER["base_url"],
                ),
                None,
            ]
        )
        monkeypatch.setattr(pre, "insert_provider_record", insert)

        await pre.create_preconfigured_providers()

        assert insert.await_count == 2

    async def test_wraps_each_insert_in_a_savepoint(self, seed, monkeypatch):
        seed.set_data({"providers": [PROVIDER, {**PROVIDER, "name": "Other"}]})
        insert = AsyncMock()
        monkeypatch.setattr(pre, "insert_provider_record", insert)

        await pre.create_preconfigured_providers()

        assert seed.session.begin_nested.call_count == 2


@pytest.mark.asyncio
class TestCreatePreconfiguredApplicationClients:
    async def test_existing_client_does_not_abort_the_rest(self, seed, monkeypatch):
        clients = [
            {"id": str(uuid.uuid4()), "client_name": name} for name in ("A", "B")
        ]
        seed.set_data({"applications": clients})
        insert = AsyncMock(side_effect=[ClientConflictError(client_name="A"), None])
        monkeypatch.setattr(pre, "insert_client_record", insert)

        await pre.create_preconfigured_application_clients()

        assert insert.await_count == 2
        assert seed.session.begin_nested.call_count == 2


@pytest.mark.asyncio
class TestCreatePreconfiguredModels:
    @pytest.fixture
    def db(self, seed, monkeypatch):
        providers = {"Melious": uuid.uuid4(), "Z.ai": uuid.uuid4()}

        async def get_provider(name, session):
            if name not in providers:
                raise ProviderNotFoundError(provider_name=name)
            return SimpleNamespace(id=providers[name], name=name)

        lookup = AsyncMock(side_effect=get_provider)
        insert = AsyncMock()
        monkeypatch.setattr(pre, "select_provider_record_by_name", lookup)
        monkeypatch.setattr(pre, "insert_provider_model", insert)
        return SimpleNamespace(
            providers=providers,
            lookup=lookup,
            insert=insert,
            set_data=seed.set_data,
            session=seed.session,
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

    async def test_passes_id_and_is_active(self, db):
        model_uuid = uuid.uuid4()
        db.set_data(
            {
                "chat_completion": {
                    "Melious": {
                        "glm-5.3": {
                            "id": str(model_uuid),
                            "name": "GLM-5.3",
                            "is_active": False,
                        }
                    }
                }
            }
        )

        await pre.create_preconfigured_models()

        kwargs = db.insert.await_args.kwargs
        assert kwargs["id"] == model_uuid
        assert kwargs["is_active"] is False

    async def test_id_and_is_active_default_when_missing(self, db):
        db.set_data({"chat_completion": {"Melious": {"glm-5.3": {"name": "GLM-5.3"}}}})

        await pre.create_preconfigured_models()

        kwargs = db.insert.await_args.kwargs
        assert kwargs["id"] is None
        assert kwargs["is_active"] is True

    @pytest.mark.parametrize("bad_id", ["not-a-uuid", 123])
    async def test_invalid_id_is_skipped(self, db, bad_id):
        db.set_data(
            {
                "chat_completion": {
                    "Melious": {
                        "bad": {"id": bad_id, "name": "Bad"},
                        "glm-5.3": {"name": "GLM-5.3"},
                    }
                }
            }
        )

        await pre.create_preconfigured_models()

        assert [c.kwargs["model_id"] for c in db.insert.await_args_list] == ["glm-5.3"]

    async def test_existing_model_is_skipped(self, db):
        db.insert.side_effect = [
            ProviderModelConflictError(model_id="a", provider_name="Melious"),
            None,
        ]
        db.set_data(
            {"chat_completion": {"Melious": {"a": {"name": "A"}, "b": {"name": "B"}}}}
        )

        await pre.create_preconfigured_models()

        assert db.insert.await_count == 2
        assert db.session.begin_nested.call_count == 2

    async def test_reads_init_provider_models_file(self, seed, monkeypatch):
        load = MagicMock(return_value={})
        monkeypatch.setattr(pre, "_load_preconfigured_data", load)

        await pre.create_preconfigured_models()

        load.assert_called_once_with(filename="init_provider_models.json")


PRICING = {"currency": "EUR", "input": 0.2, "cached_input": 0.01, "output": 1.0}


@pytest.mark.asyncio
class TestCreatePreconfiguredModelPricing:
    @pytest.fixture
    def db(self, seed, monkeypatch):
        existing = {uuid.uuid4(), uuid.uuid4()}
        seed.session.scalars = AsyncMock(return_value=iter(existing))
        insert = AsyncMock()
        monkeypatch.setattr(pre, "insert_model_pricing_by_model_uuid", insert)
        return SimpleNamespace(
            ids=sorted(existing, key=str),
            insert=insert,
            set_data=seed.set_data,
            session=seed.session,
        )

    def _models(self, **models):
        return {"chat_completion": {"Melious": models}}

    async def test_inserts_pricing_by_model_uuid(self, db):
        model_uuid = db.ids[0]
        db.set_data(self._models(a={"id": str(model_uuid), "pricing": PRICING}))

        await pre.create_preconfigured_model_pricing()

        kwargs = db.insert.await_args.kwargs
        assert kwargs["model_uuid"] == model_uuid
        assert kwargs["currency_code"] == "EUR"
        assert kwargs["input_m_tok"] == Decimal("0.2")
        assert kwargs["cache_read_m_tok"] == Decimal("0.01")
        assert kwargs["output_m_tok"] == Decimal("1.0")

    async def test_prices_are_exact_decimals(self, db):
        # 0.1 and 0.7 have no exact float form; Decimal(0.1) would be
        # 0.1000000000000000055511151231257827...
        pricing = {**PRICING, "input": 0.1, "cached_input": 0.7, "output": 2}
        db.set_data(self._models(a={"id": str(db.ids[0]), "pricing": pricing}))

        await pre.create_preconfigured_model_pricing()

        kwargs = db.insert.await_args.kwargs
        assert kwargs["input_m_tok"] == Decimal("0.1")
        assert kwargs["cache_read_m_tok"] == Decimal("0.7")
        assert kwargs["output_m_tok"] == Decimal(2)
        assert all(
            type(kwargs[k]) is Decimal
            for k in ("input_m_tok", "cache_read_m_tok", "output_m_tok")
        )

    async def test_null_prices_are_passed_as_none(self, db):
        pricing = {**PRICING, "cached_input": None}
        db.set_data(self._models(a={"id": str(db.ids[0]), "pricing": pricing}))

        await pre.create_preconfigured_model_pricing()

        assert db.insert.await_args.kwargs["cache_read_m_tok"] is None

    @pytest.mark.parametrize(
        "model",
        [
            {"name": "no pricing"},
            {"pricing": PRICING},
            {"id": "not-a-uuid", "pricing": PRICING},
            {"id": str(uuid.uuid4()), "pricing": PRICING},
        ],
        ids=["no-pricing", "no-id", "invalid-id", "unknown-id"],
    )
    async def test_model_is_skipped(self, db, model):
        db.set_data(
            self._models(bad=model, good={"id": str(db.ids[0]), "pricing": PRICING})
        )

        await pre.create_preconfigured_model_pricing()

        assert [c.kwargs["model_uuid"] for c in db.insert.await_args_list] == [
            db.ids[0]
        ]

    async def test_missing_currency_is_skipped(self, db):
        pricing = {k: v for k, v in PRICING.items() if k != "currency"}
        db.set_data(self._models(a={"id": str(db.ids[0]), "pricing": pricing}))

        await pre.create_preconfigured_model_pricing()

        db.insert.assert_not_awaited()

    async def test_existing_pricing_is_skipped(self, db):
        db.insert.side_effect = [
            ModelPricingConflictError(model_uuid=db.ids[0]),
            None,
        ]
        db.set_data(
            self._models(
                a={"id": str(db.ids[0]), "pricing": PRICING},
                b={"id": str(db.ids[1]), "pricing": PRICING},
            )
        )

        await pre.create_preconfigured_model_pricing()

        assert db.insert.await_count == 2

    async def test_wraps_each_insert_in_a_savepoint(self, db):
        db.set_data(
            self._models(
                a={"id": str(db.ids[0]), "pricing": PRICING},
                b={"id": str(db.ids[1]), "pricing": PRICING},
            )
        )

        await pre.create_preconfigured_model_pricing()

        assert db.session.begin_nested.call_count == 2

    async def test_reads_init_provider_models_file(self, seed, monkeypatch):
        load = MagicMock(return_value={})
        monkeypatch.setattr(pre, "_load_preconfigured_data", load)

        await pre.create_preconfigured_model_pricing()

        load.assert_called_once_with(filename="init_provider_models.json")


SAMPLING = {"supported": ["temperature", "top_p"], "not_supported": ["top_k"]}


@pytest.mark.asyncio
class TestCreatePreconfiguredModelSampling:
    @pytest.fixture
    def db(self, seed, monkeypatch):
        existing = {uuid.uuid4(), uuid.uuid4()}
        seed.session.scalars = AsyncMock(return_value=iter(existing))
        insert = AsyncMock()
        monkeypatch.setattr(pre, "insert_model_sampling_value_by_model_uuid", insert)
        return SimpleNamespace(
            ids=sorted(existing, key=str),
            insert=insert,
            set_data=seed.set_data,
            session=seed.session,
        )

    def _models(self, **models):
        return {"chat_completion": {"Melious": models}}

    def _inserted(self, db):
        return [
            (c.kwargs["model_id"], c.kwargs["name"], c.kwargs["is_supported"])
            for c in db.insert.await_args_list
        ]

    async def test_inserts_supported_and_not_supported_by_model_uuid(self, db):
        model_uuid = db.ids[0]
        db.set_data(self._models(a={"id": str(model_uuid), "sampling": SAMPLING}))

        await pre.create_preconfigured_model_sampling()

        assert self._inserted(db) == [
            (model_uuid, "temperature", True),
            (model_uuid, "top_p", True),
            (model_uuid, "top_k", False),
        ]

    @pytest.mark.parametrize(
        "sampling",
        [
            {"supported": ["temperature"], "not_supported": []},
            {"supported": ["temperature"]},
            {"supported": ["temperature"], "not_supported": None},
        ],
        ids=["empty-list", "missing-key", "null"],
    )
    async def test_empty_or_missing_lists_are_tolerated(self, db, sampling):
        db.set_data(self._models(a={"id": str(db.ids[0]), "sampling": sampling}))

        await pre.create_preconfigured_model_sampling()

        assert self._inserted(db) == [(db.ids[0], "temperature", True)]

    @pytest.mark.parametrize(
        "model",
        [
            {"name": "no sampling"},
            {"id": "x", "sampling": {}},
            {"sampling": SAMPLING},
            {"id": "not-a-uuid", "sampling": SAMPLING},
            {"id": str(uuid.uuid4()), "sampling": SAMPLING},
        ],
        ids=["no-sampling", "empty-sampling", "no-id", "invalid-id", "unknown-id"],
    )
    async def test_model_is_skipped(self, db, model):
        good = {"id": str(db.ids[0]), "sampling": {"supported": ["temperature"]}}
        db.set_data(self._models(bad=model, good=good))

        await pre.create_preconfigured_model_sampling()

        assert self._inserted(db) == [(db.ids[0], "temperature", True)]

    async def test_parameter_in_both_lists_is_skipped(self, db):
        sampling = {"supported": ["temperature", "top_k"], "not_supported": ["top_k"]}
        db.set_data(self._models(a={"id": str(db.ids[0]), "sampling": sampling}))

        await pre.create_preconfigured_model_sampling()

        assert self._inserted(db) == [(db.ids[0], "temperature", True)]

    async def test_existing_value_is_skipped(self, db):
        db.insert.side_effect = [
            ModelSamplingRecordConflictError(
                sampling_name="temperature", model_uuid=db.ids[0]
            ),
            None,
            None,
        ]
        db.set_data(self._models(a={"id": str(db.ids[0]), "sampling": SAMPLING}))

        await pre.create_preconfigured_model_sampling()

        assert db.insert.await_count == 3

    async def test_wraps_each_insert_in_a_savepoint(self, db):
        db.set_data(self._models(a={"id": str(db.ids[0]), "sampling": SAMPLING}))

        await pre.create_preconfigured_model_sampling()

        assert db.session.begin_nested.call_count == 3

    async def test_reads_init_provider_models_file(self, seed, monkeypatch):
        load = MagicMock(return_value={})
        monkeypatch.setattr(pre, "_load_preconfigured_data", load)

        await pre.create_preconfigured_model_sampling()

        load.assert_called_once_with(filename="init_provider_models.json")
