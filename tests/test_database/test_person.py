import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from db_helpers import make_session, params, row
from sqlalchemy.exc import IntegrityError

from core.config import config
from database.person import (
    Person,
    PersonDetails,
    PersonEmailConflictError,
    email_blind_index,
    get_or_store_person,
    get_person_by_person_id,
    update_person_email,
)
from database.schemas.user_person import PersonSchema
from security.hmac import hash_hmac

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("fake_crypto")]

EMAIL = "jane@example.com"


def _blind_index(email: str) -> str:
    return hash_hmac(content=email, key=config.BLIND_INDEX_HMAC_KEY)


class TestGetPersonByPersonId:
    async def test_returns_decrypted_details(self):
        person_id = uuid.uuid4()
        session = make_session(
            execute=[
                row(
                    id=person_id,
                    encrypted_first_name="enc:Jane",
                    encrypted_last_name="enc:Doe",
                    encrypted_email=f"enc:{EMAIL}",
                )
            ]
        )

        result = await get_person_by_person_id(session=session, person_id=person_id)

        assert result == PersonDetails(
            person_id=person_id, first_name="Jane", last_name="Doe", email=EMAIL
        )
        assert params(session.execute.await_args) == [person_id]

    async def test_returns_none_when_not_found(self):
        session = make_session(execute=[None])

        assert (
            await get_person_by_person_id(session=session, person_id=uuid.uuid4())
            is None
        )


class TestGetOrStorePerson:
    async def test_returns_existing_person_by_blind_index(self):
        existing_id = uuid.uuid4()
        session = make_session(scalar=[row(id=existing_id)])

        result = await get_or_store_person(
            session=session, first_name="Jane", last_name="Doe", email=EMAIL
        )

        assert result == Person(id=existing_id)
        assert params(session.scalar.await_args)[0] == _blind_index(EMAIL)
        session.add.assert_not_called()

    async def test_creates_encrypted_person_in_savepoint(self):
        session = make_session(scalar=[None])

        result = await get_or_store_person(
            session=session, first_name="Jane", last_name="Doe", email=EMAIL
        )

        [added] = session.added
        assert isinstance(added, PersonSchema)
        assert added.encrypted_first_name == "enc:Jane"
        assert added.encrypted_last_name == "enc:Doe"
        assert added.encrypted_email == f"enc:{EMAIL}"
        assert added.blind_index_email == _blind_index(EMAIL)
        session.begin_nested.assert_awaited_once()
        assert result == Person(id=added.id)

    async def test_concurrent_insert_rolls_back_savepoint_and_returns_winner(self):
        winner_id = uuid.uuid4()
        session = make_session(scalar=[None, row(id=winner_id)])
        nested = MagicMock(rollback=AsyncMock())
        session.begin_nested = AsyncMock(return_value=nested)
        session.flush = AsyncMock(
            side_effect=IntegrityError("INSERT", {}, Exception("duplicate"))
        )

        result = await get_or_store_person(
            session=session, first_name="Jane", last_name="Doe", email=EMAIL
        )

        nested.rollback.assert_awaited_once()
        assert result == Person(id=winner_id)

    async def test_concurrent_insert_without_winner_raises(self):
        session = make_session(scalar=[None, None])
        session.begin_nested = AsyncMock(return_value=MagicMock(rollback=AsyncMock()))
        session.flush = AsyncMock(
            side_effect=IntegrityError("INSERT", {}, Exception("duplicate"))
        )

        with pytest.raises(ValueError, match="Failed to create or retrieve person"):
            await get_or_store_person(
                session=session, first_name="Jane", last_name="Doe", email=EMAIL
            )


class TestEmailBlindIndex:
    async def test_matches_configured_hmac(self):
        assert email_blind_index(EMAIL) == _blind_index(EMAIL)


class TestUpdatePersonEmail:
    NEW_EMAIL = "jane@newco.example"

    async def test_updates_encrypted_email_and_blind_index(self):
        person_id = uuid.uuid4()
        session = make_session(scalar=[person_id])

        await update_person_email(
            session=session, person_id=person_id, email=self.NEW_EMAIL
        )

        bound = params(session.scalar.await_args)
        assert f"enc:{self.NEW_EMAIL}" in bound
        assert _blind_index(self.NEW_EMAIL) in bound
        assert person_id in bound
        # Only the encrypted value and blind index are stored, never plaintext.
        assert self.NEW_EMAIL not in bound

    async def test_update_excludes_addresses_held_by_another_person(self):
        session = make_session(scalar=[uuid.uuid4()])

        await update_person_email(
            session=session, person_id=uuid.uuid4(), email=self.NEW_EMAIL
        )

        sql = str(session.scalar.await_args.args[0].compile())
        assert "NOT (EXISTS" in sql

    async def test_raises_when_another_person_has_the_address(self):
        person_id = uuid.uuid4()
        session = make_session(scalar=[None])

        with pytest.raises(PersonEmailConflictError) as exc_info:
            await update_person_email(
                session=session, person_id=person_id, email=self.NEW_EMAIL
            )

        assert exc_info.value.person_id == person_id
