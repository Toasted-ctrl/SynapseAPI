import uuid
from unittest.mock import patch

import pytest
from db_helpers import (
    CHECK_VIOLATION,
    fake_encrypt,
    integrity_error,
    make_session,
    params,
    row,
)
from sqlalchemy.exc import IntegrityError

from database.client import (
    ClientConflictError,
    ClientIdentity,
    ClientNotFoundError,
    ClientRecordInsert,
    ClientType,
    DeactivatedClientError,
    InvalidKeyError,
    insert_client_record,
    select_client_identity_by_api_key,
    select_client_identity_by_client_id,
)

pytestmark = pytest.mark.asyncio


def make_record(**overrides) -> ClientRecordInsert:
    values = {
        "id": uuid.uuid4(),
        "api_key": "secret-key",
        "client_type": "web_app",
        "require_jwt": True,
        "is_active": True,
        "require_external_id": True,
        "owner_email": "owner@example.com",
        "client_name": "My App",
        "redirect_uri": "https://app",
    }
    return ClientRecordInsert(**{**values, **overrides})


@patch("database.client.encrypt", side_effect=fake_encrypt)
class TestInsertClientRecord:
    async def test_inserts_in_a_single_roundtrip(self, _encrypt):
        session = make_session()
        record = make_record()

        result = await insert_client_record(session=session, record=record)

        assert result.id == record.id
        assert result.client_type is ClientType.WEB_APP
        assert result.client_name == "My App"
        assert session.added[0].encrypted_client_name == "enc:My App"
        assert session.added[0].api_key_hash != "secret-key"
        session.flush.assert_awaited_once()
        session.execute.assert_not_awaited()
        session.refresh.assert_not_awaited()

    @pytest.mark.parametrize(
        "constraint",
        ["clients_pkey", "clients_api_key_hash_key", "uq_client_owner_email"],
    )
    async def test_raises_conflict_on_any_unique_violation(self, _encrypt, constraint):
        session = make_session()
        session.flush.side_effect = integrity_error(constraint=constraint)
        record = make_record()

        with pytest.raises(ClientConflictError) as exc_info:
            await insert_client_record(session=session, record=record)

        assert exc_info.value.client_id == record.id
        assert exc_info.value.client_name == "My App"
        assert "secret-key" not in str(exc_info.value)
        assert "owner@example.com" not in str(exc_info.value)

    async def test_reraises_other_integrity_errors(self, _encrypt):
        session = make_session()
        session.flush.side_effect = integrity_error(sqlstate=CHECK_VIOLATION)

        with pytest.raises(IntegrityError):
            await insert_client_record(session=session, record=make_record())


class TestSelectClientIdentityByClientId:
    async def test_returns_client_identity(self):
        client_id = uuid.uuid4()
        session = make_session(
            execute=[
                row(
                    id=client_id,
                    client_type="web_app",
                    encrypted_redirect_uri="enc:https://app",
                )
            ]
        )

        result = await select_client_identity_by_client_id(
            session=session, client_id=client_id
        )

        assert result == ClientIdentity(
            id=client_id,
            client_type=ClientType.WEB_APP,
            encrypted_redirect_uri="enc:https://app",
        )
        assert params(session.execute.await_args) == [client_id]

    async def test_raises_client_not_found_when_missing(self):
        session = make_session(execute=[None])

        with pytest.raises(ClientNotFoundError, match="No Client with ID"):
            await select_client_identity_by_client_id(
                session=session, client_id=uuid.uuid4()
            )


class TestSelectClientIdentityByApiKey:
    @patch("database.client.get_hash_sha256")
    async def test_returns_client_identity(self, mock_hash):
        mock_hash.return_value = "hashed_key_123"
        client_id = uuid.uuid4()
        session = make_session(
            execute=[
                row(
                    id=client_id,
                    api_key_hash="hashed_key_123",
                    client_type="web_app",
                    is_active=True,
                    encrypted_redirect_uri="enc:https://app",
                )
            ]
        )

        result = await select_client_identity_by_api_key(
            session=session, api_key="test_key"
        )

        assert result == ClientIdentity(
            id=client_id,
            client_type=ClientType.WEB_APP,
            encrypted_redirect_uri="enc:https://app",
        )
        mock_hash.assert_called_once_with("test_key")
        assert params(session.execute.await_args) == ["hashed_key_123"]

    @patch("database.client.get_hash_sha256")
    @pytest.mark.parametrize("client_type", list(ClientType))
    async def test_maps_each_client_type(self, mock_hash, client_type):
        mock_hash.return_value = "hashed_key_123"
        session = make_session(
            execute=[
                row(
                    id=uuid.uuid4(),
                    api_key_hash="hashed_key_123",
                    client_type=client_type.value,
                    is_active=True,
                    encrypted_redirect_uri=None,
                )
            ]
        )

        result = await select_client_identity_by_api_key(
            session=session, api_key="test_key"
        )

        assert result.client_type is client_type

    @patch("database.client.get_hash_sha256")
    async def test_raises_invalid_key_error_when_not_found(self, mock_hash):
        mock_hash.return_value = "hashed_key_123"
        session = make_session(execute=[None])

        with pytest.raises(InvalidKeyError, match="Invalid API key"):
            await select_client_identity_by_api_key(
                session=session, api_key="invalid_key"
            )

    @patch("database.client.get_hash_sha256")
    async def test_raises_deactivated_client_error_when_inactive(self, mock_hash):
        mock_hash.return_value = "hashed_key_123"
        session = make_session(
            execute=[
                row(
                    id=uuid.uuid4(),
                    api_key_hash="hashed_key_123",
                    client_type="web_app",
                    is_active=False,
                )
            ]
        )

        with pytest.raises(DeactivatedClientError, match="Client is deactivated"):
            await select_client_identity_by_api_key(session=session, api_key="test_key")
