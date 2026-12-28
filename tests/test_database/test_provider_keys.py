import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from db_helpers import make_session, params, row
from sqlalchemy.orm.exc import StaleDataError

from database.provider_keys import (
    AIProviderKeyConflictError,
    AIProviderKeyDeactivationError,
    AIProviderKeyDeactivationRecord,
    AIProviderKeyNotFoundError,
    AIProviderKeyRecord,
    _insert_provider_key,
    _select_active_provider_keys,
    _update_deactivate_provider_key,
    insert_provider_key_by_provider_id,
    insert_rotated_provider_key_by_provider_id,
    update_deactivate_provider_keys_by_provider_id,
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


class TestSelectActiveProviderKeys:
    async def test_returns_all_active_keys(self):
        keys = [row(id=uuid.uuid4()), row(id=uuid.uuid4())]
        session = make_session(execute=[keys])

        result = await _select_active_provider_keys(
            session=session, provider_id=uuid.uuid4(), now=datetime(2026, 1, 1)
        )

        assert result == keys
        assert isinstance(result, list)

    async def test_filters_on_provider_and_given_now(self):
        provider_id, now = uuid.uuid4(), datetime(2026, 1, 1)
        session = make_session(execute=[[row(id=uuid.uuid4())]])

        await _select_active_provider_keys(
            session=session, provider_id=provider_id, now=now
        )

        call = session.execute.await_args
        assert params(call) == [provider_id, now]
        sql = str(call.args[0].compile())
        assert "provider_keys.expires_at > " in sql

    async def test_orders_newest_first_without_limit(self):
        session = make_session(execute=[[row(id=uuid.uuid4())]])

        await _select_active_provider_keys(
            session=session, provider_id=uuid.uuid4(), now=datetime(2026, 1, 1)
        )

        sql = str(session.execute.await_args.args[0].compile())
        assert "ORDER BY provider_keys.created_at DESC" in sql
        assert "LIMIT" not in sql

    async def test_raises_not_found_when_no_active_key(self):
        provider_id = uuid.uuid4()
        session = make_session(execute=[[]])

        with pytest.raises(AIProviderKeyNotFoundError, match=str(provider_id)) as exc:
            await _select_active_provider_keys(
                session=session, provider_id=provider_id, now=datetime(2026, 1, 1)
            )

        assert exc.value.provider_id == provider_id


NOW = datetime(2026, 1, 1, 12, 0)


def _active_key(provider_id: uuid.UUID) -> ProviderKeySchema:
    return ProviderKeySchema(
        id=uuid.uuid4(),
        provider_id=provider_id,
        encrypted_api_key="enc:sk-old",
        api_key_short="sk-old",
        expires_at=NOW + timedelta(days=10),
        updated_by=None,
    )


class TestUpdateDeactivateProviderKey:
    async def test_expires_key_at_now_and_flushes(self):
        key = _active_key(uuid.uuid4())
        session = make_session()

        await _update_deactivate_provider_key(session=session, key=key, now=NOW)

        assert key.expires_at == NOW
        session.flush.assert_awaited_once()

    async def test_leaves_updated_by_to_the_audit_trigger(self):
        key = _active_key(uuid.uuid4())
        session = make_session()

        await _update_deactivate_provider_key(session=session, key=key, now=NOW)

        assert key.updated_by is None

    async def test_raises_deactivation_error_when_row_is_gone(self):
        key = _active_key(uuid.uuid4())
        session = make_session()
        session.flush = AsyncMock(side_effect=StaleDataError("0 rows matched"))

        with pytest.raises(AIProviderKeyDeactivationError, match=str(key.id)) as exc:
            await _update_deactivate_provider_key(session=session, key=key, now=NOW)

        assert exc.value.provider_key_id == key.id
        assert isinstance(exc.value.__cause__, StaleDataError)


class TestInsertProviderKey:
    async def test_inserts_key_expiring_expiry_days_after_given_now(self):
        provider_id, created_by = uuid.uuid4(), uuid.uuid4()
        session = make_session()

        result = await _insert_provider_key(
            session=session,
            provider_id=provider_id,
            api_key=API_KEY,
            now=NOW,
            expiry_days=7,
            created_by=created_by,
        )

        [added] = session.added
        assert added.provider_id == provider_id
        assert added.encrypted_api_key == f"enc:{API_KEY}"
        assert added.api_key_short == API_KEY[:10]
        assert added.expires_at == NOW + timedelta(days=7)
        assert added.created_by == created_by
        assert added.updated_by == created_by
        session.flush.assert_awaited_once()
        assert result == AIProviderKeyRecord(
            provider_id=provider_id,
            api_key_short=API_KEY[:10],
            expires_at=NOW + timedelta(days=7),
            created_at=added.created_at,
        )

    async def test_runs_no_queries(self):
        session = make_session()

        await _insert_provider_key(
            session=session,
            provider_id=uuid.uuid4(),
            api_key=API_KEY,
            now=NOW,
            expiry_days=30,
            created_by=None,
        )

        session.execute.assert_not_awaited()


class TestInsertRotatedProviderKeyByProviderId:
    @staticmethod
    def _session(provider_id, old_keys):
        # execute: set_audit_admin, the Provider row lock, the active-keys select.
        return make_session(execute=[None, provider_id, old_keys])

    async def test_deactivates_all_active_keys_and_inserts_new_key(self):
        provider_id, admin_id = uuid.uuid4(), uuid.uuid4()
        old = [_active_key(provider_id), _active_key(provider_id)]
        session = self._session(provider_id, old)

        result = await insert_rotated_provider_key_by_provider_id(
            session=session,
            provider_id=provider_id,
            updated_by=admin_id,
            new_api_key=API_KEY,
            expiry_days=7,
        )

        [new] = session.added
        # The old keys end at the same moment the new key starts.
        start = new.expires_at - timedelta(days=7)
        assert [k.expires_at for k in old] == [start, start]
        assert new.provider_id == provider_id
        assert new.encrypted_api_key == f"enc:{API_KEY}"
        assert new.created_by == admin_id
        assert new.updated_by == admin_id
        assert result.provider_id == provider_id
        assert result.api_key_short == API_KEY[:10]
        assert result.expires_at == new.expires_at
        assert result.created_at == new.created_at

    async def test_deactivates_old_keys_before_inserting(self):
        provider_id = uuid.uuid4()
        old = [_active_key(provider_id)]
        session = self._session(provider_id, old)
        added_at_flush = []

        async def _flush():
            added_at_flush.append(list(session.added))

        session.flush = AsyncMock(side_effect=_flush)

        await insert_rotated_provider_key_by_provider_id(
            session=session,
            provider_id=provider_id,
            updated_by=uuid.uuid4(),
            new_api_key=API_KEY,
            expiry_days=30,
        )

        # First flush: the deactivation, with nothing added yet; then the insert.
        assert [len(a) for a in added_at_flush] == [0, 1]

    async def test_sets_audit_admin_then_locks_then_selects(self):
        provider_id, admin_id = uuid.uuid4(), uuid.uuid4()
        session = self._session(provider_id, [_active_key(provider_id)])

        await insert_rotated_provider_key_by_provider_id(
            session=session,
            provider_id=provider_id,
            updated_by=admin_id,
            new_api_key=API_KEY,
            expiry_days=30,
        )

        audit, lock, select_keys = session.execute.await_args_list
        assert "set_config" in str(audit.args[0])
        # The audit trigger copies this setting into updated_by.
        assert str(admin_id) in params(audit)
        lock_sql = str(lock.args[0].compile())
        assert "FROM provider_records" in lock_sql
        assert "FOR UPDATE" in lock_sql
        assert params(lock) == [provider_id]
        assert "FROM provider_keys" in str(select_keys.args[0].compile())
        assert params(select_keys)[0] == provider_id

    async def test_raises_not_found_when_provider_does_not_exist(self):
        provider_id = uuid.uuid4()
        session = make_session(execute=[None, None])

        with pytest.raises(ProviderNotFoundError) as exc:
            await insert_rotated_provider_key_by_provider_id(
                session=session,
                provider_id=provider_id,
                updated_by=uuid.uuid4(),
                new_api_key=API_KEY,
                expiry_days=30,
            )

        assert exc.value.provider_id == provider_id
        session.add.assert_not_called()

    async def test_raises_key_not_found_when_no_active_key(self):
        provider_id = uuid.uuid4()
        session = self._session(provider_id, [])

        with pytest.raises(AIProviderKeyNotFoundError) as exc:
            await insert_rotated_provider_key_by_provider_id(
                session=session,
                provider_id=provider_id,
                updated_by=uuid.uuid4(),
                new_api_key=API_KEY,
                expiry_days=30,
            )

        assert exc.value.provider_id == provider_id
        session.add.assert_not_called()
        session.flush.assert_not_awaited()

    async def test_inserts_nothing_when_deactivation_fails(self):
        provider_id = uuid.uuid4()
        old = _active_key(provider_id)
        session = self._session(provider_id, [old])
        session.flush = AsyncMock(side_effect=StaleDataError("0 rows matched"))

        with pytest.raises(AIProviderKeyDeactivationError) as exc:
            await insert_rotated_provider_key_by_provider_id(
                session=session,
                provider_id=provider_id,
                updated_by=uuid.uuid4(),
                new_api_key=API_KEY,
                expiry_days=30,
            )

        assert exc.value.provider_key_id == old.id
        session.add.assert_not_called()

    async def test_default_expiry_is_30_days(self):
        provider_id = uuid.uuid4()
        session = self._session(provider_id, [_active_key(provider_id)])

        before = datetime.now(UTC).replace(tzinfo=None)
        result = await insert_rotated_provider_key_by_provider_id(
            session=session,
            provider_id=provider_id,
            updated_by=uuid.uuid4(),
            new_api_key=API_KEY,
        )
        after = datetime.now(UTC).replace(tzinfo=None)

        assert before + timedelta(days=30) <= result.expires_at
        assert result.expires_at <= after + timedelta(days=30)


class TestUpdateDeactivateProviderKeysByProviderId:
    @staticmethod
    def _session(provider_id, keys):
        # execute: set_audit_admin, the Provider row lock, the active-keys select.
        return make_session(execute=[None, provider_id, keys])

    async def test_deactivates_all_active_keys_at_one_moment(self):
        provider_id = uuid.uuid4()
        keys = [_active_key(provider_id), _active_key(provider_id)]
        session = self._session(provider_id, keys)

        before = datetime.now(UTC).replace(tzinfo=None)
        result = await update_deactivate_provider_keys_by_provider_id(
            session=session, provider_id=provider_id, updated_by=uuid.uuid4()
        )
        after = datetime.now(UTC).replace(tzinfo=None)

        assert result == AIProviderKeyDeactivationRecord(
            provider_id=provider_id,
            deactivated_count=2,
            deactivated_at=result.deactivated_at,
        )
        assert before <= result.deactivated_at <= after
        assert [k.expires_at for k in keys] == [result.deactivated_at] * 2
        assert session.flush.await_count == 2

    async def test_adds_no_new_key(self):
        provider_id = uuid.uuid4()
        session = self._session(provider_id, [_active_key(provider_id)])

        await update_deactivate_provider_keys_by_provider_id(
            session=session, provider_id=provider_id, updated_by=uuid.uuid4()
        )

        session.add.assert_not_called()

    async def test_sets_audit_admin_then_locks_then_selects(self):
        provider_id, admin_id = uuid.uuid4(), uuid.uuid4()
        session = self._session(provider_id, [_active_key(provider_id)])

        await update_deactivate_provider_keys_by_provider_id(
            session=session, provider_id=provider_id, updated_by=admin_id
        )

        audit, lock, select_keys = session.execute.await_args_list
        assert "set_config" in str(audit.args[0])
        # The audit trigger copies this setting into updated_by.
        assert str(admin_id) in params(audit)
        lock_sql = str(lock.args[0].compile())
        assert "FROM provider_records" in lock_sql
        assert "FOR UPDATE" in lock_sql
        assert params(lock) == [provider_id]
        assert "FROM provider_keys" in str(select_keys.args[0].compile())
        assert params(select_keys)[0] == provider_id

    async def test_raises_not_found_when_provider_does_not_exist(self):
        provider_id = uuid.uuid4()
        session = make_session(execute=[None, None])

        with pytest.raises(ProviderNotFoundError) as exc:
            await update_deactivate_provider_keys_by_provider_id(
                session=session, provider_id=provider_id, updated_by=uuid.uuid4()
            )

        assert exc.value.provider_id == provider_id
        session.flush.assert_not_awaited()

    async def test_raises_key_not_found_when_no_active_key(self):
        provider_id = uuid.uuid4()
        session = self._session(provider_id, [])

        with pytest.raises(AIProviderKeyNotFoundError) as exc:
            await update_deactivate_provider_keys_by_provider_id(
                session=session, provider_id=provider_id, updated_by=uuid.uuid4()
            )

        assert exc.value.provider_id == provider_id
        session.flush.assert_not_awaited()

    async def test_raises_deactivation_error_when_key_row_is_gone(self):
        provider_id = uuid.uuid4()
        key = _active_key(provider_id)
        session = self._session(provider_id, [key])
        session.flush = AsyncMock(side_effect=StaleDataError("0 rows matched"))

        with pytest.raises(AIProviderKeyDeactivationError) as exc:
            await update_deactivate_provider_keys_by_provider_id(
                session=session, provider_id=provider_id, updated_by=uuid.uuid4()
            )

        assert exc.value.provider_key_id == key.id
