from uuid import UUID

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from database.provider_configurations import (
    ProviderKeyConfiguration,
    select_all_provider_configurations,
)


async def select_provider_requiring_key(
    session: AsyncSession, provider_id: UUID
) -> ProviderKeyConfiguration:
    """Returns the Provider, after checking that it exists and takes an API key.

    provider_keys has no foreign key to provider_records, so the Provider's
    existence is checked here before writing a key.

    Raises:
        HTTPException 404: If the Provider does not exist.
        HTTPException 400: If the Provider does not require an API key.
    """
    registry = await select_all_provider_configurations(
        session=session, include_inactive=True
    )
    provider = next((p for p in registry if p.id == provider_id), None)
    if provider is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Provider {provider_id} does not exist.",
        )
    if not provider.requires_api_key:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Provider '{provider.name}' does not require an API key.",
        )
    return provider
