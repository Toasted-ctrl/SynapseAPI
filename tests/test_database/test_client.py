import uuid
from unittest.mock import patch

import pytest
from db_helpers import make_session, params, row

from database.client import (
    ClientIdentity,
    ClientNotFoundError,
    ClientType,
    InvalidKeyError,
    select_client_identity_from_api_key,
    select_client_identity_from_client_id,
)

pytestmark = pytest.mark.asyncio


class TestSelectClientIdentityFromClientId:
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

        result = await select_client_identity_from_client_id(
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

        with pytest.raises(ClientNotFoundError, match="No Client found"):
            await select_client_identity_from_client_id(
                session=session, client_id=uuid.uuid4()
            )


class TestSelectClientIdentityFromApiKey:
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

        result = await select_client_identity_from_api_key(
            session=session, api_key="test_key"
        )

        assert result == ClientIdentity(
            id=client_id,
            client_type=ClientType.WEB_APP,
            encrypted_redirect_uri="enc:https://app",
        )
        mock_hash.assert_called_once_with("test_key")
        stmt = session.execute.await_args.args[0]
        assert params(session.execute.await_args) == ["hashed_key_123"]
        assert "clients.is_active" in str(stmt)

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

        result = await select_client_identity_from_api_key(
            session=session, api_key="test_key"
        )

        assert result.client_type is client_type

    @patch("database.client.get_hash_sha256")
    async def test_raises_invalid_key_error_when_not_found(self, mock_hash):
        mock_hash.return_value = "hashed_key_123"
        session = make_session(execute=[None])

        with pytest.raises(InvalidKeyError, match="Invalid API key"):
            await select_client_identity_from_api_key(
                session=session, api_key="invalid_key"
            )

    @patch("database.client.get_hash_sha256")
    async def test_raises_invalid_key_error_when_inactive(self, mock_hash):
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

        with pytest.raises(InvalidKeyError, match="Invalid API key"):
            await select_client_identity_from_api_key(
                session=session, api_key="test_key"
            )
