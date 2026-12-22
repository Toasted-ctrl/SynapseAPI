import uuid
from datetime import UTC, datetime, timedelta

import pytest
from db_helpers import make_session, row
from sqlalchemy.dialects import postgresql

from database.provider_configurations import (
    ProviderKeyConfiguration,
    ProviderKeyRegistry,
    select_all_provider_configurations,
)
from providers.dataclasses import LangChainCon

pytestmark = pytest.mark.asyncio

LC = next(iter(LangChainCon)).value


def provider_row(name, requires_api_key=True, key=False, expires_at=None, **kw):
    return row(
        id=kw.get("id", uuid.uuid4()),
        name=name,
        base_url=f"https://{name.lower()}.example",
        langchain_con=LC,
        internal=False,
        requires_api_key=requires_api_key,
        use_responses_api=kw.get("use_responses_api", False),
        api_key_id=uuid.uuid4() if key else None,
        encrypted_api_key=f"enc:{name}" if key else None,
        api_key_short=f"{name}"[:10] if key else None,
        expires_at=expires_at if key else None,
    )


class TestSelectAllProviderConfigurations:
    async def test_provider_with_unexpired_key_is_configured(self):
        expiry = datetime.now(UTC).replace(tzinfo=None) + timedelta(days=5)
        r = provider_row("Anthropic", key=True, expires_at=expiry)
        session = make_session(execute=[[r]])

        reg = await select_all_provider_configurations(session)

        assert isinstance(reg, ProviderKeyRegistry)
        p = reg["Anthropic"]
        assert isinstance(p, ProviderKeyConfiguration)
        assert p.api_key_configured is True
        assert p.api_key_id == r.api_key_id
        assert p.encrypted_api_key == "enc:Anthropic"
        assert p.api_key_expiry_date == expiry
        assert p.langchain_con == LangChainCon(LC)
        assert reg.not_configured == []

    async def test_provider_without_key_is_kept_and_not_configured(self):
        session = make_session(execute=[[provider_row("OpenAI")]])

        reg = await select_all_provider_configurations(session)

        p = reg.OpenAI
        assert p.api_key_configured is False
        assert p.encrypted_api_key is None
        assert p.api_key_id is None
        assert reg.not_configured == ["OpenAI"]

    async def test_use_responses_api_is_carried_per_provider(self):
        session = make_session(
            execute=[
                [
                    provider_row("OpenAI", use_responses_api=True),
                    provider_row("Mistral"),
                ]
            ]
        )

        reg = await select_all_provider_configurations(session)

        assert reg.OpenAI.use_responses_api is True
        assert reg.Mistral.use_responses_api is False

    async def test_provider_not_requiring_key_is_never_not_configured(self):
        session = make_session(
            execute=[[provider_row("Ollama", requires_api_key=False)]]
        )

        reg = await select_all_provider_configurations(session)

        assert reg.Ollama.api_key_configured is False
        assert reg.not_configured == []

    async def test_duplicate_unexpired_keys_keep_first_row(self):
        pid = uuid.uuid4()
        later = datetime.now(UTC).replace(tzinfo=None) + timedelta(days=20)
        earlier = later - timedelta(days=10)
        first = provider_row("Anthropic", key=True, expires_at=later, id=pid)
        second = provider_row("Anthropic", key=True, expires_at=earlier, id=pid)
        session = make_session(execute=[[first, second]])

        reg = await select_all_provider_configurations(session)

        assert len(reg) == 1
        assert reg.Anthropic.api_key_id == first.api_key_id

    async def test_empty_table_returns_empty_registry(self):
        session = make_session(execute=[[]])

        reg = await select_all_provider_configurations(session)

        assert len(reg) == 0
        assert reg.names == []

    async def test_query_outer_joins_on_unexpired_keys(self):
        session = make_session(execute=[[]])

        await select_all_provider_configurations(session, include_inactive=True)

        stmt = session.execute.await_args.args[0]
        sql = str(stmt.compile(dialect=postgresql.dialect()))
        assert "LEFT OUTER JOIN provider_keys ON" in sql
        assert "provider_keys.expires_at >" in sql
        assert "WHERE" not in sql  # expiry filter must not drop key-less Providers

    async def test_leaves_out_inactive_providers_by_default(self):
        session = make_session(execute=[[]])

        await select_all_provider_configurations(session)

        stmt = session.execute.await_args.args[0]
        sql = str(stmt.compile(dialect=postgresql.dialect()))
        where = sql.split("WHERE", 1)[1].split("ORDER BY", 1)[0]
        assert "provider_records.is_active" in where
        assert "expires_at" not in where  # expiry filter stays in the join

    async def test_include_inactive_drops_the_is_active_filter(self):
        session = make_session(execute=[[]])

        await select_all_provider_configurations(session, include_inactive=True)

        stmt = session.execute.await_args.args[0]
        sql = str(stmt.compile(dialect=postgresql.dialect()))
        assert "is_active" not in sql


class TestProviderKeyRegistry:
    async def test_unknown_provider_raises_attribute_error(self):
        reg = ProviderKeyRegistry(providers=[])

        with pytest.raises(AttributeError, match="Nope"):
            reg.Nope
        assert "Nope" not in reg
