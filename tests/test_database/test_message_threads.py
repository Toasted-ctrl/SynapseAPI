import uuid

import pytest
from db_helpers import make_session, params

from database.message_threads import (
    ThreadNotFoundError,
    insert_message_thread,
    select_message_thread_by_thread_id,
)
from database.schemas.message_threads import MessageThreadSchema


class TestMessageThreadSchema:
    def test_id_generated_by_database(self):
        column = MessageThreadSchema.__table__.c.id

        assert column.server_default is not None
        assert "gen_random_uuid()" in str(column.server_default.arg)


@pytest.mark.asyncio
class TestInsertMessageThread:
    async def test_stores_thread_and_returns_database_generated_id(self):
        user_id = uuid.uuid4()
        session = make_session()

        result = await insert_message_thread(session=session, user_id=user_id)

        [added] = session.added
        assert isinstance(added, MessageThreadSchema)
        assert added.user_id == user_id
        session.flush.assert_awaited_once()
        # The id is assigned by the database on flush, not passed in.
        assert isinstance(result, uuid.UUID)
        assert added.id == result

    async def test_does_not_commit(self):
        session = make_session()

        await insert_message_thread(session=session, user_id=uuid.uuid4())

        session.commit.assert_not_awaited()


@pytest.mark.asyncio
class TestSelectMessageThreadByThreadId:
    async def test_returns_thread_id_when_owned_by_user(self):
        thread_id, user_id = uuid.uuid4(), uuid.uuid4()
        session = make_session(execute=[thread_id])

        result = await select_message_thread_by_thread_id(
            session=session, user_id=user_id, thread_id=thread_id
        )

        assert result == thread_id

    async def test_filters_by_thread_id_and_user_id(self):
        thread_id, user_id = uuid.uuid4(), uuid.uuid4()
        session = make_session(execute=[thread_id])

        await select_message_thread_by_thread_id(
            session=session, user_id=user_id, thread_id=thread_id
        )

        session.execute.assert_awaited_once()
        assert params(session.execute.await_args) == [thread_id, user_id]

    async def test_raises_when_not_found_or_not_owned(self):
        # Missing threads and other users' threads return no row from the
        # query, so both cases raise the same error.
        session = make_session(execute=[None])

        with pytest.raises(ThreadNotFoundError, match="Invalid Thread ID"):
            await select_message_thread_by_thread_id(
                session=session, user_id=uuid.uuid4(), thread_id=uuid.uuid4()
            )

    async def test_does_not_create_thread_when_not_found(self):
        session = make_session(execute=[None])

        with pytest.raises(ThreadNotFoundError):
            await select_message_thread_by_thread_id(
                session=session, user_id=uuid.uuid4(), thread_id=uuid.uuid4()
            )

        assert session.added == []
        session.flush.assert_not_awaited()
