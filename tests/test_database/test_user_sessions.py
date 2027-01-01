import uuid

import pytest
from db_helpers import make_session

from database.schemas.user_sessions import UserSessionSchema
from database.user_sessions import (
    InvalidSessionIdError,
    delete_session_by_session_id,
    insert_session,
)
from security.hash import get_hash_sha256

pytestmark = pytest.mark.asyncio


class TestInsertSession:
    async def test_stores_hash_and_returns_raw_session_id(self):
        user_id = uuid.uuid4()
        session = make_session()

        session_id = await insert_session(session=session, user_id=user_id)

        [added] = session.added
        assert isinstance(added, UserSessionSchema)
        assert added.user_id == user_id
        assert added.session_id_hash == get_hash_sha256(session_id)
        assert added.session_id_hash != session_id

    async def test_generates_unique_session_ids(self):
        session = make_session()
        user_id = uuid.uuid4()

        first = await insert_session(session=session, user_id=user_id)
        second = await insert_session(session=session, user_id=user_id)

        assert first != second


class TestDeleteSessionBySessionId:
    async def test_returns_user_id_of_deleted_session(self):
        user_id = uuid.uuid4()
        session = make_session(execute=[user_id])

        result = await delete_session_by_session_id(
            session=session, session_id="raw-id", client_id=uuid.uuid4()
        )

        assert result == user_id

    async def test_filters_on_hash_and_client(self):
        client_id = uuid.uuid4()
        session = make_session(execute=[uuid.uuid4()])

        await delete_session_by_session_id(
            session=session, session_id="raw-id", client_id=client_id
        )

        statement = session.execute.call_args.args[0]
        assert statement.is_delete
        params = statement.compile().params.values()
        assert get_hash_sha256("raw-id") in params
        assert "raw-id" not in params
        assert client_id in params

    async def test_raises_when_no_session_matches(self):
        session = make_session(execute=[None])

        with pytest.raises(InvalidSessionIdError):
            await delete_session_by_session_id(
                session=session, session_id="raw-id", client_id=uuid.uuid4()
            )
