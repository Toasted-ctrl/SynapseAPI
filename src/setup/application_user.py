from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from database.client import ClientType
from database.person import (
    PersonEmailConflictError,
    PersonEmailExistsError,
    PersonRecord,
    email_blind_index,
    insert_person,
    select_person_by_email,
    update_person_email,
)
from database.user import (
    ExternalLoginUser,
    UserConflictError,
    UserIdentity,
    UserLoginIdentity,
    insert_user,
    select_user_by_external_login,
    select_user_login_identity_by_person_and_client,
)

log = get_logger()


class ApplicationUserLoginMismatchError(Exception):
    """Raised when an external login resolves (by email) to an existing User
    that is bound to a different external account."""

    def __init__(self, user_id: UUID, client_id: UUID):
        self.user_id = user_id
        self.client_id = client_id
        super().__init__(
            f"External login does not match the account bound to User "
            f"'{user_id}' on Client '{client_id}'"
        )


@dataclass(frozen=True)
class VerifiedApplicationUser:
    client_id: UUID
    user_id: UUID
    person_id: UUID


def _verify_login_matches(
    user: UserLoginIdentity, login_provider: str, external_id: str
) -> UserIdentity:
    """Ensures the incoming external login is the one the User is bound to.

    The User was found via the Person's email, but email is not a stable
    identity: addresses can be reassigned to a different external account.
    Only the provider's subject (external_id) identifies the account, so any
    difference, including a stored None, is rejected rather than rebound.
    """
    if user.login_provider != login_provider or user.external_id != external_id:
        raise ApplicationUserLoginMismatchError(
            user_id=user.user_id, client_id=user.client_id
        )
    return UserIdentity(
        user_id=user.user_id, person_id=user.person_id, client_id=user.client_id
    )


async def _sync_person_email(
    session: AsyncSession, user: ExternalLoginUser, email: str
) -> None:
    """Updates the Person's email if the external account's address changed.

    If another Person already has the new address, the email is left unchanged
    and the login still proceeds: the external login, not the email, is what
    identifies the User.
    """
    if user.blind_index_email == email_blind_index(email):
        return
    try:
        # Savepoint so a failed update cannot abort the caller's transaction.
        async with session.begin_nested():
            await update_person_email(
                session=session, person_id=user.person_id, email=email
            )
    except PersonEmailConflictError:
        log.warning(
            f"Email address of Person '{user.person_id}' changed at the login "
            f"provider, but another Person already has the new address; "
            f"keeping the stored address."
        )


async def _select_or_insert_person(
    session: AsyncSession, first_name: str, last_name: str, email: str
) -> PersonRecord:
    """Returns the Person with this email, inserting one if there is none.

    For an existing Person the stored names are returned, which may differ from
    the given ones.
    """
    person = await select_person_by_email(session=session, email=email)
    if person is not None:
        log.info(f"Person already exists, using existing record: '{person.person_id}'")
        return person
    try:
        return await insert_person(
            session=session, first_name=first_name, last_name=last_name, email=email
        )
    except PersonEmailExistsError:
        # A concurrent request inserted this Person first.
        log.info("Concurrent insert detected, fetching existing Person record.")
        person = await select_person_by_email(session=session, email=email)
        if person is None:
            raise
        return person


async def get_or_create_application_user(
    first_name: str,
    last_name: str,
    client_id: UUID,
    login_provider: str,
    email: str,
    external_id: str,
    session: AsyncSession,
) -> VerifiedApplicationUser:
    """Stores or fetches a new frontend WEBAPP User.

    A returning User is found by their external login (e.g. Google sub), so a
    changed email address keeps the same User, and the Person's email is
    updated to match. Only an external login not yet seen on the Client is
    matched to a Person by email.

    Raises:
        ApplicationUserLoginMismatchError: If a User already exists for this
            Person and Client but is bound to a different external login.
    """

    log.debug(f"Creating or fetching User for Client with Client ID {client_id}.")

    known = await select_user_by_external_login(
        session=session,
        client_id=client_id,
        login_provider=login_provider,
        external_id=external_id,
    )
    if known is not None:
        await _sync_person_email(session=session, user=known, email=email)
        return VerifiedApplicationUser(
            client_id=client_id, user_id=known.user_id, person_id=known.person_id
        )

    # First login with this external account on this Client.
    person = await _select_or_insert_person(
        session=session, first_name=first_name, last_name=last_name, email=email
    )

    existing = await select_user_login_identity_by_person_and_client(
        session=session, person_id=person.person_id, client_id=client_id
    )

    if existing is not None:
        # The Person (matched by email) already has a User here, bound to a
        # different external account; this raises unless a concurrent request
        # created it for this same login in the meantime.
        user = _verify_login_matches(existing, login_provider, external_id)
    else:
        try:
            # Savepoint so a conflicting insert only rolls back this insert,
            # leaving the session usable for the re-selects below.
            async with session.begin_nested():
                user = await insert_user(
                    session=session,
                    person_id=person.person_id,
                    client_id=client_id,
                    client_type=ClientType.WEB_APP,
                    login_provider=login_provider,
                    external_id=external_id,
                )
            log.info(f"Added User with User ID: {user.user_id}.")
        except UserConflictError:
            # A concurrent request inserted a conflicting User first.
            log.info("Concurrent insert detected, fetching existing User record.")
            known = await select_user_by_external_login(
                session=session,
                client_id=client_id,
                login_provider=login_provider,
                external_id=external_id,
            )
            if known is not None:
                return VerifiedApplicationUser(
                    client_id=client_id,
                    user_id=known.user_id,
                    person_id=known.person_id,
                )
            # Not this login, so the Person's User was created for a
            # different external account; verify it (which raises).
            existing = await select_user_login_identity_by_person_and_client(
                session=session, person_id=person.person_id, client_id=client_id
            )
            if existing is None:
                raise
            user = _verify_login_matches(existing, login_provider, external_id)

    return VerifiedApplicationUser(
        client_id=client_id, user_id=user.user_id, person_id=person.person_id
    )
