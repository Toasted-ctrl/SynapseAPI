import uuid

import pytest
from db_helpers import make_session

from database.message_run_content import (
    MessageRunNotFoundError,
    insert_message_run_content,
    select_message_run_thread_id_by_run_id,
)
from database.schemas.message_run_content import MessageRunContentSchema

THREAD_ID = uuid.uuid4()
USER_ID = uuid.uuid4()


class TestInsertMessageRunContent:
    pytestmark = pytest.mark.asyncio

    async def test_inserts_row_and_returns_id(self):
        session = make_session()

        result = await insert_message_run_content(
            session=session,
            thread_id=THREAD_ID,
            user_id=USER_ID,
        )

        [added] = session.added
        assert isinstance(added, MessageRunContentSchema)
        assert added.thread_id == THREAD_ID
        assert added.user_id == USER_ID
        assert result == added.id
        assert isinstance(result, uuid.UUID)
        session.flush.assert_awaited_once()
        session.refresh.assert_not_awaited()


class TestSelectMessageRunThreadIdByRunId:
    pytestmark = pytest.mark.asyncio

    async def test_returns_thread_id_of_the_users_run(self):
        session = make_session(execute=[THREAD_ID])
        run_id = uuid.uuid4()

        result = await select_message_run_thread_id_by_run_id(
            session=session, run_id=run_id, user_id=USER_ID
        )

        assert result == THREAD_ID
        query = session.execute.await_args.args[0].compile()
        assert set(query.params.values()) == {run_id, USER_ID}

    async def test_raises_when_not_found(self):
        session = make_session(execute=[None])

        with pytest.raises(MessageRunNotFoundError):
            await select_message_run_thread_id_by_run_id(
                session=session, run_id=uuid.uuid4(), user_id=USER_ID
            )
