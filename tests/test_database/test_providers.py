import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from db_helpers import (
    FOREIGN_KEY_VIOLATION,
    integrity_error,
    make_session,
    params,
    row,
)
from sqlalchemy.exc import IntegrityError

from database.provider_records import (
    NoProvidersFoundError,
    ProviderConflictError,
    ProviderNotFoundError,
    ProviderRecord,
    delete_provider_record_by_id,
    insert_provider_record,
    select_all_provider_records,
    select_provider_id_by_provider_name,
    select_provider_record_by_name,
    update_provider_record,
)
from database.schemas.provider_records import ProviderSchema
from providers.dataclasses import LangChainCon


def _provider_row(
    name="Ollama-1",
    internal=True,
    requires_api_key=None,
    id=None,
    host=None,
    mac_address=None,
    is_active=True,
    **extra,
):
    return row(
        id=id or uuid.uuid4(),
        name=name,
        base_url=f"http://{name.lower()}",
        internal=internal,
        requires_api_key=not internal if requires_api_key is None else requires_api_key,
        langchain_con="ChatOllama" if internal else "ChatOpenAI",
        use_responses_api=extra.pop("use_responses_api", False),
        is_active=is_active,
        mac_address=mac_address,
        host=host,
        **extra,
    )


@pytest.mark.asyncio
class TestInsertProviderRecord:
    """Tests for the insert_provider_record function."""

    KWARGS = dict(
        name="TestProvider",
        base_url="http://test-provider.com",
        internal=False,
        requires_api_key=True,
        langchain_con=LangChainCon.OPENAI,
        mac_address="AA:BB:CC:DD:EE:FF",
    )

    async def test_inserts_new_provider_record_successfully(self):
        """Test that a new provider record is inserted and returned correctly."""
        session = make_session()

        result = await insert_provider_record(session=session, **self.KWARGS)

        # Verify the provider was added to the session
        [added] = session.added
        assert isinstance(added, ProviderSchema)
        assert added.name == "TestProvider"
        assert added.base_url == "http://test-provider.com"
        assert added.internal is False
        assert added.requires_api_key is True
        assert added.langchain_con == "ChatOpenAI"
        assert added.mac_address == "AA:BB:CC:DD:EE:FF"
        assert added.is_active is True

        # Verify flush was called
        session.flush.assert_awaited_once()

        # Verify the returned ProviderRecord dataclass
        assert isinstance(result, ProviderRecord)
        assert result.name == "TestProvider"
        assert result.base_url == "http://test-provider.com"
        assert result.internal is False
        assert result.requires_api_key is True
        assert result.langchain_con == "ChatOpenAI"
        assert result.mac_address == "AA:BB:CC:DD:EE:FF"
        assert result.is_active is True

    async def test_stamps_created_by_and_updated_by(self):
        """The UPDATE audit trigger does not fire on INSERT, so both are set directly."""
        admin_id = uuid.uuid4()
        session = make_session()

        await insert_provider_record(
            session=session, created_by=admin_id, **self.KWARGS
        )

        [added] = session.added
        assert added.created_by == admin_id
        assert added.updated_by == admin_id

    async def test_raises_error_when_provider_record_exists(self):
        """Test that ProviderConflictError is raised when a duplicate provider record exists."""
        session = make_session()
        session.flush = AsyncMock(side_effect=integrity_error())

        with pytest.raises(ProviderConflictError) as exc:
            await insert_provider_record(session=session, **self.KWARGS)

        assert "name 'TestProvider'" in str(exc.value)
        session.flush.assert_awaited_once()

    async def test_performs_no_existence_check_before_insert(self):
        session = make_session()

        await insert_provider_record(session=session, **self.KWARGS)

        session.execute.assert_not_awaited()

    async def test_non_unique_integrity_error_propagates(self):
        session = make_session()
        session.flush = AsyncMock(
            side_effect=integrity_error(sqlstate=FOREIGN_KEY_VIOLATION)
        )

        with pytest.raises(IntegrityError):
            await insert_provider_record(session=session, **self.KWARGS)

    async def test_inserts_inactive_provider(self):
        session = make_session()

        result = await insert_provider_record(
            session=session, is_active=False, **self.KWARGS
        )

        [added] = session.added
        assert added.is_active is False
        assert result.is_active is False

    async def test_inserts_provider_record_without_mac_address(self):
        """Test that a provider record can be inserted without a MAC address."""
        kwargs = {k: v for k, v in self.KWARGS.items() if k != "mac_address"}
        kwargs["mac_address"] = None
        session = make_session()

        result = await insert_provider_record(session=session, **kwargs)

        [added] = session.added
        assert added.mac_address is None
        assert result.mac_address is None

    async def test_inserts_internal_provider_record(self):
        """Test that an internal provider record is inserted correctly."""
        kwargs = {
            **self.KWARGS,
            "internal": True,
            "requires_api_key": False,
            "langchain_con": LangChainCon.OLLAMA,
        }
        session = make_session()

        result = await insert_provider_record(session=session, **kwargs)

        [added] = session.added
        assert added.internal is True
        assert added.requires_api_key is False
        assert added.langchain_con == "ChatOllama"
        assert result.internal is True
        assert result.requires_api_key is False

    async def test_different_provider_records_can_exist(self):
        """Test that provider records with different attributes can both exist."""
        session = make_session()

        await insert_provider_record(
            session=session,
            name="TestProvider",
            base_url="http://test-provider.com",
            internal=False,
            requires_api_key=True,
            langchain_con=LangChainCon.OPENAI,
        )

        [added] = session.added
        assert added.internal is False
        assert added.requires_api_key is True

    async def test_same_name_with_different_attributes_raises_error(self):
        """Names are unique, so a different base_url does not make it a new provider."""
        session = make_session()
        session.flush = AsyncMock(side_effect=integrity_error())

        with pytest.raises(ProviderConflictError) as exc:
            await insert_provider_record(
                session=session,
                **{**self.KWARGS, "base_url": "http://somewhere-else.com"},
            )

        assert "name 'TestProvider'" in str(exc.value)

    async def test_uses_given_id(self):
        provider_id = uuid.uuid4()
        session = make_session()

        result = await insert_provider_record(
            session=session, id=provider_id, **self.KWARGS
        )

        [added] = session.added
        assert added.id == provider_id
        assert result.id == provider_id

    async def test_generates_id_when_none_given(self):
        session = make_session()

        result = await insert_provider_record(session=session, **self.KWARGS)

        assert isinstance(result.id, uuid.UUID)

    async def test_stores_host(self):
        session = make_session()

        result = await insert_provider_record(
            session=session, host="mlai01", **self.KWARGS
        )

        [added] = session.added
        assert added.host == "mlai01"
        assert result.host == "mlai01"


@pytest.mark.asyncio
class TestUpdateProviderRecord:
    """Tests for the update_provider_record function."""

    async def test_updates_given_fields(self):
        p = _provider_row(name="OpenAI", internal=False)
        session = make_session(execute=[p, None])

        result = await update_provider_record(
            session=session,
            id=p.id,
            base_url="https://api.openai.example/v1",
            use_responses_api=True,
            is_active=False,
        )

        assert p.base_url == "https://api.openai.example/v1"
        assert p.use_responses_api is True
        assert p.is_active is False
        assert isinstance(result, ProviderRecord)
        assert result.id == p.id
        assert result.name == "OpenAI"
        assert result.base_url == "https://api.openai.example/v1"
        assert result.use_responses_api is True
        assert result.is_active is False
        session.flush.assert_awaited_once()

    async def test_leaves_omitted_fields_unchanged(self):
        p = _provider_row(name="OpenAI", internal=False, use_responses_api=True)
        session = make_session(execute=[p, None])

        await update_provider_record(session=session, id=p.id, is_active=False)

        assert p.base_url == "http://openai"
        assert p.use_responses_api is True
        assert p.is_active is False

    async def test_filters_on_provider_record_id(self):
        p = _provider_row()
        session = make_session(execute=[p, None])

        await update_provider_record(session=session, id=p.id, is_active=False)

        assert params(session.execute.await_args_list[0]) == [p.id]

    async def test_records_updating_admin(self):
        admin_id = uuid.uuid4()
        p = _provider_row()
        session = make_session(execute=[p, None])

        await update_provider_record(
            session=session, id=p.id, is_active=False, updated_by=admin_id
        )

        # The audit trigger copies this setting into updated_by.
        assert params(session.execute.await_args) == [
            "app.admin_id",
            str(admin_id),
            True,
        ]

    async def test_marks_system_change_without_admin(self):
        p = _provider_row()
        session = make_session(execute=[p, None])

        await update_provider_record(session=session, id=p.id, is_active=False)

        assert params(session.execute.await_args) == ["app.admin_id", "", True]

    async def test_raises_when_not_found(self):
        provider_id = uuid.uuid4()
        session = make_session(execute=[None])

        with pytest.raises(ProviderNotFoundError) as exc:
            await update_provider_record(
                session=session, id=provider_id, is_active=False
            )

        assert str(provider_id) in str(exc.value)
        session.flush.assert_not_awaited()

    async def test_raises_conflict_when_base_url_taken(self):
        p = _provider_row()
        session = make_session(execute=[p, None])
        session.flush = AsyncMock(side_effect=integrity_error())

        with pytest.raises(ProviderConflictError) as exc:
            await update_provider_record(
                session=session, id=p.id, base_url="http://taken.example"
            )

        assert str(exc.value) == (
            "Provider with base URL 'http://taken.example' already exists"
        )

    async def test_non_unique_integrity_error_propagates(self):
        p = _provider_row()
        session = make_session(execute=[p, None])
        session.flush = AsyncMock(
            side_effect=integrity_error(sqlstate=FOREIGN_KEY_VIOLATION)
        )

        with pytest.raises(IntegrityError):
            await update_provider_record(
                session=session, id=p.id, base_url="http://new.example"
            )


@pytest.mark.asyncio
class TestDeleteProviderRecordById:
    """Tests for the delete_provider_record_by_id function."""

    async def test_deletes_existing_provider_record_and_returns_record(self):
        """Test that an existing provider record is deleted and the record is returned."""
        provider_id = uuid.uuid4()
        existing = _provider_row(id=provider_id, name="DeleteMe", internal=True)
        session = make_session(execute=[existing])

        result = await delete_provider_record_by_id(id=provider_id, session=session)

        assert isinstance(result, ProviderRecord)
        assert result.id == provider_id
        assert result.name == "DeleteMe"
        session.delete.assert_called_once_with(existing)

    async def test_raises_error_when_provider_record_not_found(self):
        """Test that ProviderNotFoundError is raised when the provider record doesn't exist."""
        provider_id = uuid.uuid4()
        session = make_session(execute=[None])

        with pytest.raises(ProviderNotFoundError) as exc:
            await delete_provider_record_by_id(id=provider_id, session=session)

        assert f"Unable to find Provider with ID {provider_id}" in str(exc.value)
        session.delete.assert_not_called()

    async def test_filters_on_provider_record_id(self):
        """Test that the query filters on the provider record ID."""
        provider_id = uuid.uuid4()
        session = make_session(execute=[_provider_row(id=provider_id)])

        await delete_provider_record_by_id(id=provider_id, session=session)

        assert params(session.execute.await_args) == [provider_id]

    async def test_returns_correct_record_when_multiple_provider_records_exist(self):
        """Test that the correct provider record is deleted when multiple provider records exist."""
        target_id = uuid.uuid4()
        # The execute will return the first matching provider record
        # We'll mock it to return our target provider record
        target_provider = _provider_row(id=target_id, name="Target", internal=False)
        session = make_session(execute=[target_provider])

        result = await delete_provider_record_by_id(id=target_id, session=session)

        assert isinstance(result, ProviderRecord)
        assert result.id == target_id
        assert result.name == "Target"
        session.delete.assert_called_once_with(target_provider)


@pytest.mark.asyncio
class TestSelectAllProviderRecords:
    """Tests for the select_all_provider_records function."""

    async def test_returns_all_provider_records(self):
        """Test that all provider records are returned as ProviderRecord dataclass instances."""
        ollama = _provider_row(name="Ollama", internal=True)
        openai = _provider_row(name="OpenAI", internal=False)

        async def mock_execute(*_):
            result = MagicMock()
            result.scalars.return_value.all.return_value = [ollama, openai]
            return result

        session = MagicMock()
        session.execute = AsyncMock(side_effect=mock_execute)

        result = await select_all_provider_records(session=session)

        assert len(result) == 2
        assert all(isinstance(r, ProviderRecord) for r in result)
        names = [r.name for r in result]
        assert "Ollama" in names
        assert "OpenAI" in names

    async def test_returns_provider_records_with_all_attributes(self):
        """Test that all attributes are correctly mapped to ProviderRecord."""
        provider_row = _provider_row(
            name="TestProvider",
            internal=True,
            requires_api_key=False,
            mac_address="AA:BB:CC:DD:EE:FF",
            host="test-host",
        )

        async def mock_execute(*_):
            result = MagicMock()
            result.scalars.return_value.all.return_value = [provider_row]
            return result

        session = MagicMock()
        session.execute = AsyncMock(side_effect=mock_execute)

        result = await select_all_provider_records(session=session)

        assert len(result) == 1
        record = result[0]
        assert record.id == provider_row.id
        assert record.name == "TestProvider"
        assert record.base_url == "http://testprovider"
        assert record.internal is True
        assert record.requires_api_key is False
        assert record.langchain_con == "ChatOllama"
        assert record.mac_address == "AA:BB:CC:DD:EE:FF"
        assert record.host == "test-host"

    async def test_raises_error_when_no_providers_exist(self):
        """Test that NoProvidersFoundError is raised when no provider records exist."""

        async def mock_execute(*_):
            result = MagicMock()
            result.scalars.return_value.all.return_value = []
            return result

        session = MagicMock()
        session.execute = AsyncMock(side_effect=mock_execute)

        with pytest.raises(NoProvidersFoundError):
            await select_all_provider_records(session=session)

    async def test_returns_single_provider_record(self):
        """Test that a single provider record is returned correctly."""
        single_provider = _provider_row(name="SoloProvider", internal=False)

        async def mock_execute(*_):
            result = MagicMock()
            result.scalars.return_value.all.return_value = [single_provider]
            return result

        session = MagicMock()
        session.execute = AsyncMock(side_effect=mock_execute)

        result = await select_all_provider_records(session=session)

        assert len(result) == 1
        assert result[0].name == "SoloProvider"
        assert result[0].internal is False

    async def test_empty_database_raises_error(self):
        """Test that querying an empty database raises NoProvidersFoundError."""

        async def mock_execute(*_):
            result = MagicMock()
            result.scalars.return_value.all.return_value = []
            return result

        session = MagicMock()
        session.execute = AsyncMock(side_effect=mock_execute)

        with pytest.raises(NoProvidersFoundError):
            await select_all_provider_records(session=session)


@pytest.mark.asyncio
class TestNoProvidersFoundError:
    """Tests for the NoProvidersFoundError exception."""

    async def test_can_be_raised_with_default_message(self):
        """Test that NoProvidersFoundError can be raised with the default message."""
        with pytest.raises(NoProvidersFoundError) as exc:
            raise NoProvidersFoundError()

        assert isinstance(exc.value, NoProvidersFoundError)
        assert str(exc.value) == "No Provider records found in the database."

    async def test_can_be_raised_with_custom_message(self):
        """Test that NoProvidersFoundError can be raised with a custom message."""
        custom_message = "Custom error message"
        with pytest.raises(NoProvidersFoundError) as exc:
            raise NoProvidersFoundError(custom_message)

        assert str(exc.value) == custom_message


@pytest.mark.asyncio
class TestSelectProviderRecordByName:
    async def test_returns_provider(self):
        provider = _provider_row(name="Anthropic", internal=False, host=None)
        session = make_session(execute=[provider])

        result = await select_provider_record_by_name(name="Anthropic", session=session)

        assert isinstance(result, ProviderRecord)
        assert result.id == provider.id
        assert result.name == "Anthropic"
        assert params(session.execute.await_args) == ["Anthropic"]

    async def test_raises_when_not_found(self):
        session = make_session(execute=[None])

        with pytest.raises(ProviderNotFoundError, match="Grok / xAI"):
            await select_provider_record_by_name(name="Grok / xAI", session=session)


@pytest.mark.asyncio
class TestSelectProviderIdByProviderName:
    async def test_returns_provider_id(self):
        provider_id = uuid.uuid4()
        session = make_session(execute=[provider_id])

        result = await select_provider_id_by_provider_name(
            session=session, name="Anthropic"
        )

        assert result == provider_id
        assert params(session.execute.await_args) == ["Anthropic"]

    async def test_raises_when_missing(self):
        session = make_session(execute=[None])

        with pytest.raises(ProviderNotFoundError, match="Anthropic"):
            await select_provider_id_by_provider_name(session=session, name="Anthropic")
