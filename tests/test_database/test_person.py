import uuid

import pytest
from db_helpers import make_session, params, row
from sqlalchemy.dialects import postgresql

from core.config import config
from database.person import (
    PersonEmailConflictError,
    PersonEmailExistsError,
    PersonNotFoundError,
    PersonRecord,
    email_blind_index,
    insert_person,
    select_person_by_email,
    select_person_by_person_id,
    update_person_email,
)
from security.hmac import hash_hmac

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("fake_crypto")]

EMAIL = "jane@example.com"


def _blind_index(email: str) -> str:
    return hash_hmac(content=email, key=config.BLIND_INDEX_HMAC_KEY)


class TestSelectPersonByPersonId:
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

        result = await select_person_by_person_id(session=session, person_id=person_id)

        assert result == PersonRecord(
            person_id=person_id, first_name="Jane", last_name="Doe", email=EMAIL
        )
        assert params(session.execute.await_args) == [person_id]

    async def test_raises_when_not_found(self):
        person_id = uuid.uuid4()
        session = make_session(execute=[None])

        with pytest.raises(PersonNotFoundError) as exc_info:
            await select_person_by_person_id(session=session, person_id=person_id)

        assert exc_info.value.person_id == person_id


class TestSelectPersonByEmail:
    async def test_returns_decrypted_person_by_blind_index(self):
        person_id = uuid.uuid4()
        session = make_session(
            scalar=[
                row(
                    id=person_id,
                    encrypted_first_name="enc:Jane",
                    encrypted_last_name="enc:Doe",
                    encrypted_email=f"enc:{EMAIL}",
                )
            ]
        )

        result = await select_person_by_email(session=session, email=EMAIL)

        assert result == PersonRecord(
            person_id=person_id, first_name="Jane", last_name="Doe", email=EMAIL
        )
        bound = params(session.scalar.await_args)
        assert bound == [_blind_index(EMAIL)]

    async def test_returns_none_when_not_found(self):
        session = make_session(scalar=[None])

        assert await select_person_by_email(session=session, email=EMAIL) is None


class TestInsertPerson:
    async def test_inserts_encrypted_person(self):
        person_id = uuid.uuid4()
        session = make_session(scalar=[person_id])

        result = await insert_person(
            session=session, first_name="Jane", last_name="Doe", email=EMAIL
        )

        assert result == PersonRecord(
            person_id=person_id, first_name="Jane", last_name="Doe", email=EMAIL
        )
        bound = params(session.scalar.await_args)
        assert {"enc:Jane", "enc:Doe", f"enc:{EMAIL}", _blind_index(EMAIL)} <= set(
            bound
        )
        # Only encrypted values and the blind index are stored, never plaintext.
        assert not {"Jane", "Doe", EMAIL} & set(bound)

    async def test_skips_duplicate_email_without_failing_the_statement(self):
        session = make_session(scalar=[uuid.uuid4()])

        await insert_person(
            session=session, first_name="Jane", last_name="Doe", email=EMAIL
        )

        sql = str(
            session.scalar.await_args.args[0].compile(dialect=postgresql.dialect())
        )
        assert "ON CONFLICT (blind_index_email) DO NOTHING" in sql
        session.begin_nested.assert_not_called()

    async def test_raises_when_email_already_exists(self):
        session = make_session(scalar=[None])

        with pytest.raises(PersonEmailExistsError):
            await insert_person(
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
