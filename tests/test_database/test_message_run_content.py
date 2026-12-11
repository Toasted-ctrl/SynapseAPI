import uuid

import pytest
from db_helpers import make_session

from database.message_run_content import insert_message_run_content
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
        session.refresh.assert_awaited_once_with(added)
