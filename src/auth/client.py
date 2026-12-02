from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from database.client import (
    ClientIdentity,
    DeactivatedClientError,
    InvalidKeyError,
    select_client_identity_from_api_key,
)
from database.session import get_db_session

log = get_logger()


api_key_header = APIKeyHeader(name="X-API-Key")


async def authenticate_client(
    api_key: str = Security(api_key_header),
    session: AsyncSession = Depends(get_db_session),
) -> ClientIdentity:
    """Verifies that the client belonging to the API key exists in the database.
    Return ClientIdentity dataclass if so, else raises HTTPException."""

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing API Key"
        )
    try:
        c: ClientIdentity = await select_client_identity_from_api_key(
            session=session, api_key=api_key
        )
    except InvalidKeyError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail=f"{str(e)}"
        )
    except DeactivatedClientError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"{str(e)}, please contact your administrator",
        )
    return c
