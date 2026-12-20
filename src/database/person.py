import uuid
from dataclasses import dataclass

from sqlalchemy import exists, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from core.config import config
from core.logging import get_logger
from database.schemas.user_person import PersonSchema
from security.encryption import decrypt, encrypt
from security.hmac import hash_hmac

log = get_logger()


class PersonEmailConflictError(Exception):
    """Raised when a Person's email cannot be changed because another Person
    already has that address."""

    def __init__(self, person_id: uuid.UUID):
        self.person_id = person_id
        super().__init__(
            f"Cannot change the email of Person '{person_id}': "
            f"another Person already has that address"
        )


def email_blind_index(email: str) -> str:
    """The blind index an email address is stored and looked up by."""
    return hash_hmac(content=email, key=config.BLIND_INDEX_HMAC_KEY)


@dataclass(frozen=True)
class PersonDetails:
    person_id: uuid.UUID
    first_name: str
    last_name: str
    email: str


async def get_person_by_person_id(
    session: AsyncSession, person_id: uuid.UUID
) -> PersonDetails | None:
    """Retrieves a Person's data by searching for their ID."""

    person = (
        await session.execute(select(PersonSchema).where(PersonSchema.id == person_id))
    ).scalar_one_or_none()

    if not person:
        return None

    return PersonDetails(
        person_id=person.id,
        first_name=decrypt(person.encrypted_first_name),
        last_name=decrypt(person.encrypted_last_name),
        email=decrypt(person.encrypted_email),
    )


@dataclass(frozen=True)
class Person:
    id: uuid.UUID


async def get_or_store_person(
    session: AsyncSession, first_name: str, last_name: str, email: str
) -> Person:
    """Stores a new or retrieves an existing person from the database."""

    blind_index_email_value = email_blind_index(email)

    existing = await session.scalar(
        select(PersonSchema)
        .where(PersonSchema.blind_index_email == blind_index_email_value)
        .limit(1)
    )

    if existing:
        log.info(
            f"Person already exists, returning existing record: '{existing.id}'..."
        )
        return Person(id=existing.id)

    person = PersonSchema(
        encrypted_email=encrypt(content=email),
        encrypted_first_name=encrypt(content=first_name),
        encrypted_last_name=encrypt(last_name),
        blind_index_email=blind_index_email_value,
    )

    try:
        # Creating savepoint to avoid race condition, but to not roll back ALL changes
        nested = await session.begin_nested()
        session.add(person)
        await session.flush()

    except IntegrityError:
        await nested.rollback()
        log.info("Concurrent insert detected, fetching existing Person record...")

        existing = await session.scalar(
            select(PersonSchema)
            .where(PersonSchema.blind_index_email == blind_index_email_value)
            .limit(1)
        )

        if existing is None:
            raise ValueError(f"Failed to create or retrieve person with email: {email}")
        return Person(id=existing.id)

    log.debug(f"Created new Person with id: '{person.id}...'")
    return Person(id=person.id)


async def update_person_email(
    session: AsyncSession, person_id: uuid.UUID, email: str
) -> None:
    """Changes a Person's email address (encrypted value and blind index).

    The change is skipped if another Person already has the address, so two
    Persons never end up sharing one; that check and the update are a single
    statement. The Person must exist.

    Raises:
        PersonEmailConflictError: If another Person already has the address.
    """
    blind_index = email_blind_index(email)
    other = aliased(PersonSchema)
    updated = await session.scalar(
        update(PersonSchema)
        .where(
            PersonSchema.id == person_id,
            ~exists().where(
                other.blind_index_email == blind_index, other.id != person_id
            ),
        )
        .values(encrypted_email=encrypt(content=email), blind_index_email=blind_index)
        .returning(PersonSchema.id)
        .execution_options(synchronize_session="fetch")
    )
    if updated is None:
        raise PersonEmailConflictError(person_id=person_id)
    log.info(f"Updated email address of Person '{person_id}'")
