import uuid

import pytest
from db_helpers import make_session

from database.message_threads import insert_message_thread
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
