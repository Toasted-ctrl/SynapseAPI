from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from database.client import (
    ClientIdentity,
    DeactivatedClientError,
    InvalidKeyError,
    select_client_identity_by_api_key,
)
from database.session import get_db_session

log = get_logger()


api_key_header = APIKeyHeader(name="X-API-Key")
# Not required on their own: authenticate_bearer_client accepts either of the two.
optional_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
optional_bearer_header = HTTPBearer(
    auto_error=False, description="The API key, sent as a Bearer token."
)


async def _identify_client(
    session: AsyncSession, api_key: str | None
) -> ClientIdentity:
    """Returns the active client the API key belongs to, else raises a 401."""
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing API Key"
        )
    try:
        return await select_client_identity_by_api_key(session=session, api_key=api_key)
    except InvalidKeyError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=f"{str(e)}"
        )
    except DeactivatedClientError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"{str(e)}, please contact your administrator",
        )


async def authenticate_client(
    api_key: str = Security(api_key_header),
    session: AsyncSession = Depends(get_db_session),
) -> ClientIdentity:
    """Verifies that the client belonging to the API key exists in the database.
    Return ClientIdentity dataclass if so, else raises HTTPException."""
    return await _identify_client(session=session, api_key=api_key)


async def authenticate_bearer_client(
    bearer: HTTPAuthorizationCredentials | None = Security(optional_bearer_header),
    api_key: str | None = Security(optional_api_key_header),
    session: AsyncSession = Depends(get_db_session),
) -> ClientIdentity:
    """Like authenticate_client, but also accepts the API key as a Bearer token, which
    is how OpenAI-style clients send it. The Bearer token wins if both are sent."""
    return await _identify_client(
        session=session, api_key=bearer.credentials if bearer else api_key
    )
