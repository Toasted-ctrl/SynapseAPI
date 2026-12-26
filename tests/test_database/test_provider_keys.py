import uuid
from datetime import UTC, datetime, timedelta

import pytest
from db_helpers import make_session, params

from database.provider_keys import (
    AIProviderKeyConflictError,
    AIProviderKeyRecord,
    insert_provider_key_by_provider_id,
)
from database.provider_records import ProviderNotFoundError
from database.schemas.provider_keys import ProviderKeySchema

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("fake_crypto")]

API_KEY = "sk-1234567890abcdef"


class TestInsertProviderKeyByProviderId:
    async def test_inserts_encrypted_key_and_returns_record(self):
        provider_id, created_by = uuid.uuid4(), uuid.uuid4()
        session = make_session(execute=[uuid.uuid4(), None])

        result = await insert_provider_key_by_provider_id(
            session=session,
            provider_id=provider_id,
            api_key=API_KEY,
            created_by=created_by,
        )

        [added] = session.added
        assert isinstance(added, ProviderKeySchema)
        assert added.provider_id == provider_id
        assert added.encrypted_api_key == f"enc:{API_KEY}"
        assert added.api_key_short == API_KEY[:10]
        assert added.created_by == created_by
        assert added.updated_by == created_by
        session.flush.assert_awaited_once()
        session.refresh.assert_not_awaited()
        assert isinstance(result, AIProviderKeyRecord)
        assert result.provider_id == provider_id
        assert result.api_key_short == API_KEY[:10]
        assert isinstance(result.expires_at, datetime)
        assert isinstance(result.created_at, datetime)

    async def test_default_expiry_is_30_days(self):
        session = make_session(execute=[uuid.uuid4(), None])

        before = datetime.now(UTC).replace(tzinfo=None)
        result = await insert_provider_key_by_provider_id(
            session=session, provider_id=uuid.uuid4(), api_key=API_KEY
        )
        after = datetime.now(UTC).replace(tzinfo=None)

        assert before + timedelta(days=30) <= result.expires_at
        assert result.expires_at <= after + timedelta(days=30)

    async def test_custom_expiry_days(self):
        session = make_session(execute=[uuid.uuid4(), None])

        before = datetime.now(UTC).replace(tzinfo=None)
        result = await insert_provider_key_by_provider_id(
            session=session, provider_id=uuid.uuid4(), api_key=API_KEY, expiry_days=7
        )
        after = datetime.now(UTC).replace(tzinfo=None)

        assert before + timedelta(days=7) <= result.expires_at
        assert result.expires_at <= after + timedelta(days=7)

    async def test_created_by_defaults_to_none(self):
        session = make_session(execute=[uuid.uuid4(), None])

        await insert_provider_key_by_provider_id(
            session=session, provider_id=uuid.uuid4(), api_key=API_KEY
        )

        [added] = session.added
        assert added.created_by is None
        assert added.updated_by is None

    async def test_existence_check_filters_on_provider_and_unexpired(self):
        provider_id = uuid.uuid4()
        session = make_session(execute=[uuid.uuid4(), None])

        await insert_provider_key_by_provider_id(
            session=session, provider_id=provider_id, api_key=API_KEY
        )

        bound = params(session.execute.await_args)
        assert bound[0] == provider_id
        assert isinstance(bound[1], datetime)

    async def test_locks_provider_before_checking_for_a_key(self):
        provider_id = uuid.uuid4()
        session = make_session(execute=[provider_id, None])

        await insert_provider_key_by_provider_id(
            session=session, provider_id=provider_id, api_key=API_KEY
        )

        lock, check = session.execute.await_args_list
        lock_sql = str(lock.args[0].compile())
        assert "FROM provider_records" in lock_sql
        assert "FOR UPDATE" in lock_sql
        assert params(lock) == [provider_id]
        assert "FROM provider_keys" in str(check.args[0].compile())

    async def test_raises_not_found_when_provider_does_not_exist(self):
        provider_id = uuid.uuid4()
        session = make_session(execute=[None])

        with pytest.raises(ProviderNotFoundError) as exc:
            await insert_provider_key_by_provider_id(
                session=session, provider_id=provider_id, api_key=API_KEY
            )

        assert exc.value.provider_id == provider_id
        session.add.assert_not_called()

    async def test_raises_conflict_when_unexpired_key_exists(self):
        provider_id = uuid.uuid4()
        session = make_session(execute=[uuid.uuid4(), uuid.uuid4()])

        with pytest.raises(AIProviderKeyConflictError, match=str(provider_id)) as exc:
            await insert_provider_key_by_provider_id(
                session=session, provider_id=provider_id, api_key=API_KEY
            )

        assert exc.value.provider_id == provider_id
        session.add.assert_not_called()
        session.flush.assert_not_awaited()

    async def test_short_key_truncated_to_10_chars(self):
        session = make_session(execute=[uuid.uuid4(), None])

        result = await insert_provider_key_by_provider_id(
            session=session, provider_id=uuid.uuid4(), api_key=API_KEY
        )

        [added] = session.added
        assert len(added.api_key_short) == 10
        assert added.api_key_short == result.api_key_short
