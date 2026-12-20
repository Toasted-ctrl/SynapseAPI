from dataclasses import dataclass
from uuid import UUID, uuid4

from sqlalchemy import exists, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from core.config import config
from core.logging import get_logger
from database.schemas.user_person import PersonSchema
from security.encryption import decrypt, encrypt
from security.hmac import hash_hmac

log = get_logger()


class PersonNotFoundError(Exception):
    """Raised when a Person cannot be found."""

    def __init__(self, person_id: UUID):
        self.person_id = person_id
        super().__init__(f"No Person with Person ID {person_id}")


class PersonEmailConflictError(Exception):
    """Raised when a Person's email cannot be changed because another Person
    already has that address."""

    def __init__(self, person_id: UUID):
        self.person_id = person_id
        super().__init__(
            f"Cannot change the email of Person '{person_id}': "
            f"another Person already has that address"
        )


class PersonEmailExistsError(Exception):
    """Raised when a new Person cannot be inserted because another Person
    already has that email address."""

    def __init__(self):
        super().__init__("A Person with this email address already exists")


def email_blind_index(email: str) -> str:
    """The blind index an email address is stored and looked up by."""
    return hash_hmac(content=email, key=config.BLIND_INDEX_HMAC_KEY)


@dataclass(frozen=True)
class PersonRecord:
    person_id: UUID
    first_name: str
    last_name: str
    email: str


def _to_person_record(person: PersonSchema) -> PersonRecord:
    """Builds a PersonRecord from a PersonSchema row, decrypting its fields."""
    return PersonRecord(
        person_id=person.id,
        first_name=decrypt(person.encrypted_first_name),
        last_name=decrypt(person.encrypted_last_name),
        email=decrypt(person.encrypted_email),
    )


async def select_person_by_person_id(
    session: AsyncSession, person_id: UUID
) -> PersonRecord:
    """Retrieves a Person's data by searching for their ID.

    Raises:
        PersonNotFoundError: If no Person with the given ID exists.
    """

    try:
        p = (
            await session.execute(
                select(PersonSchema).where(PersonSchema.id == person_id)
            )
        ).scalar_one()
    except NoResultFound as e:
        raise PersonNotFoundError(person_id=person_id) from e
    return _to_person_record(p)


async def select_person_by_email(
    session: AsyncSession, email: str
) -> PersonRecord | None:
    """Retrieves a Person by email address (via its blind index).

    Returns None if no Person has the address.
    """
    person = await session.scalar(
        select(PersonSchema).where(
            PersonSchema.blind_index_email == email_blind_index(email)
        )
    )
    return _to_person_record(person) if person else None


async def insert_person(
    session: AsyncSession, first_name: str, last_name: str, email: str
) -> PersonRecord:
    """Inserts a new Person with encrypted details.

    A duplicate address is skipped by the database (ON CONFLICT DO NOTHING)
    instead of failing the statement, so the caller's transaction stays usable
    without a savepoint.

    Raises:
        PersonEmailExistsError: If a Person with this email already exists.
    """
    person_id = await session.scalar(
        insert(PersonSchema)
        .values(
            id=uuid4(),
            encrypted_email=encrypt(content=email),
            encrypted_first_name=encrypt(content=first_name),
            encrypted_last_name=encrypt(content=last_name),
            blind_index_email=email_blind_index(email),
        )
        .on_conflict_do_nothing(index_elements=[PersonSchema.blind_index_email])
        .returning(PersonSchema.id)
    )
    if person_id is None:
        raise PersonEmailExistsError()

    log.debug(f"Created new Person with id: '{person_id}'")
    return PersonRecord(
        person_id=person_id, first_name=first_name, last_name=last_name, email=email
    )


async def update_person_email(
    session: AsyncSession, person_id: UUID, email: str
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
