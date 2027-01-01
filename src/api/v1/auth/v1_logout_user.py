from fastapi import APIRouter, Cookie, Depends, HTTPException, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.auth._session_cookie import delete_session_cookie
from auth.client import authenticate_client
from core.logging import get_logger
from database.client import ClientIdentity, ClientType
from database.session import get_db_session
from database.user_sessions import InvalidSessionIdError, delete_session_by_session_id

log = get_logger()

router = APIRouter()


@router.post(
    "/auth/logout",
    description=(
        "Log the user out of a web app: ends the session in the session cookie and "
        "removes the cookie. Needs both the web app's API key and the session cookie."
    ),
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    tags=["Auth"],
)
async def logout_user(
    client: ClientIdentity = Depends(authenticate_client),
    session_id: str | None = Cookie(default=None),
    session: AsyncSession = Depends(get_db_session),
) -> Response:
    if client.client_type is not ClientType.WEB_APP:
        log.warning(
            f"Rejected logout for Client '{client.id}' "
            f"with client_type '{client.client_type.value}'."
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Logout is only available for web app clients",
        )

    if not session_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing session cookie"
        )

    try:
        user_id = await delete_session_by_session_id(
            session=session, session_id=session_id, client_id=client.id
        )
    except InvalidSessionIdError as e:
        # The cookie is left alone: it may hold a valid session of another Client.
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))

    response = Response(status_code=status.HTTP_204_NO_CONTENT)
    delete_session_cookie(response=response)

    log.debug(f"Logged out User '{user_id}' of Client '{client.id}'.")

    return response
