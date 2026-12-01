from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from database.client import (
    ClientIdentitySelect,
    InvalidKeyError,
    select_client_identity_from_api_key,
)
from database.session import get_db_session

log = get_logger()


api_key_header = APIKeyHeader(name="X-API-Key")


async def authenticate_client(
    api_key: str = Security(api_key_header),
    session: AsyncSession = Depends(get_db_session),
) -> ClientIdentitySelect:
    """Verifies that the client belonging to the API key exists in the database.
    Return ClientIdentitySelect dataclass if so, else raises HTTPException."""

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing API Key"
        )
    try:
        c: ClientIdentitySelect = await select_client_identity_from_api_key(
            session=session, api_key=api_key
        )
    except InvalidKeyError as e:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(e))
    return c
