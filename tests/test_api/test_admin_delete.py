import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.admin.models import v1_delete_model
from api.v1.admin.providers import v1_delete_provider
from database.provider_models import (
    ProviderModelInUseError,
    ProviderModelNotFoundError,
)
from database.provider_records import ProviderInUseError, ProviderNotFoundError

pytestmark = pytest.mark.asyncio

ID = uuid.uuid4()
MODEL = (v1_delete_model, "delete_provider_model", "admin_delete_model")
PROVIDER = (
    v1_delete_provider,
    "delete_provider_record_by_id",
    "admin_delete_provider",
)


@pytest.mark.parametrize(
    ("target", "error", "expected"),
    [
        (MODEL, ProviderModelNotFoundError(id=ID), status.HTTP_404_NOT_FOUND),
        (
            MODEL,
            ProviderModelInUseError(id=ID, model_id="m", provider_name="p"),
            status.HTTP_409_CONFLICT,
        ),
        (PROVIDER, ProviderNotFoundError(provider_id=ID), status.HTTP_404_NOT_FOUND),
        (PROVIDER, ProviderInUseError(id=ID, name="p"), status.HTTP_409_CONFLICT),
    ],
)
async def test_maps_errors_to_status_codes(monkeypatch, target, error, expected):
    module, delete, endpoint = target
    clear_cache = AsyncMock()
    monkeypatch.setattr(module, delete, AsyncMock(side_effect=error))
    monkeypatch.setattr(module, "clear_providers_cache", clear_cache)

    with pytest.raises(HTTPException) as exc:
        await getattr(module, endpoint)(id=ID, session=MagicMock(spec=AsyncSession))

    assert exc.value.status_code == expected
    assert exc.value.detail == str(error)
    clear_cache.assert_not_awaited()
