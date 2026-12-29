from fastapi import Cookie, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from auth.client import authenticate_bearer_client, authenticate_client
from core.logging import get_logger
from database.client import ClientIdentity, ClientType
from database.session import get_db_session
from database.transcription import (
    TranscriptionUserAccessError,
    select_user_transcription_access_by_user_id,
)
from database.user import (
    UserIdentity,
    UserNotFoundError,
    select_user_identity_from_client_id,
    select_user_person_record_by_user_id,
)
from database.user_sessions import (
    InvalidSessionIdError,
    WebUserSessionSelect,
    select_user_web_session,
)

log = get_logger()


async def _resolve_user(
    client: ClientIdentity, session: AsyncSession, session_id: str | None
) -> UserIdentity:
    """Resolves an authenticated ClientIdentity to a UserIdentity.
    Returns UserIdentity if valid, otherwise raises HTTPException."""

    match client.client_type:
        case ClientType.WEB_APP:
            if not session_id:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Missing session cookie",
                )
            try:
                user_session: WebUserSessionSelect = await select_user_web_session(
                    session=session, session_id=session_id
                )
            except InvalidSessionIdError as e:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e)
                )
            try:
                user = await select_user_person_record_by_user_id(
                    session=session, user_id=user_session.user_id
                )
            except UserNotFoundError as e:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e)
                )
            log.debug(f"Returning User with ID {user.user_id}.")
            return user
        case ClientType.USER_CLI | ClientType.SERVICE_ACCOUNT:
            try:
                user = await select_user_identity_from_client_id(
                    session=session, client_id=client.id
                )
            except UserNotFoundError as e:
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e)
                )
            log.debug(f"Returning User with ID {user.user_id}.")
            return user
        case _:
            log.error(f"Invalid client_type: {client.client_type}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Unexpected error. Please contact your administrator.",
            )


async def authenticate_user(
    client: ClientIdentity = Depends(authenticate_client),
    session: AsyncSession = Depends(get_db_session),
    session_id: str | None = Cookie(default=None),
) -> UserIdentity:
    """Returns the User of a client that sent its key in the X-API-Key header."""
    return await _resolve_user(client=client, session=session, session_id=session_id)


async def authenticate_bearer_user(
    client: ClientIdentity = Depends(authenticate_bearer_client),
    session: AsyncSession = Depends(get_db_session),
    session_id: str | None = Cookie(default=None),
) -> UserIdentity:
    """Returns the User of a client that sent its key as a Bearer token, or in the
    X-API-Key header."""
    return await _resolve_user(client=client, session=session, session_id=session_id)


async def authorize_transcription_user(
    user: UserIdentity = Depends(authenticate_bearer_user),
    session: AsyncSession = Depends(get_db_session),
) -> UserIdentity:
    """Returns the User of a client that sent its key as a Bearer token, or in the
    X-API-Key header, if they have transcription access, else raises
    HTTPException with 403."""
    try:
        await select_user_transcription_access_by_user_id(
            session=session, user_id=user.user_id
        )
    except TranscriptionUserAccessError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    return user
