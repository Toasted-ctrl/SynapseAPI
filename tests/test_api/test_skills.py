import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.documents import v1_skills as endpoint
from api.v1.documents.models import SkillReplace
from database.user import UserIdentity
from database.user_documents import UserDocumentConflictError
from database.user_skills import UserSkillNotFoundError

pytestmark = pytest.mark.asyncio

USER = UserIdentity(
    user_id=uuid.uuid4(), person_id=uuid.uuid4(), client_id=uuid.uuid4()
)
SKILL_ID = uuid.uuid4()
NAME_TAKEN = UserDocumentConflictError(
    user_id=USER.user_id, scope="user_vs_skills", name="n"
)
NOT_FOUND = UserSkillNotFoundError(user_id=USER.user_id, skill_id=SKILL_ID)


async def _get(skill_id: str = str(SKILL_ID)):
    return await endpoint.get_skill(
        skill_id=skill_id,
        scope="user_vs_skills",
        user=USER,
        session=MagicMock(spec=AsyncSession),
    )


async def _put(scope: str = "user_vs_skills"):
    return await endpoint.put_skill(
        scope=scope,
        payload=SkillReplace(
            skill_id=SKILL_ID, name="n", description="d", skill_text="t"
        ),
        user=USER,
        session=MagicMock(spec=AsyncSession),
    )


class TestGetSkill:
    async def test_missing_skill_is_404(self, monkeypatch):
        monkeypatch.setattr(
            endpoint, "select_user_skill_by_skill_id", AsyncMock(side_effect=NOT_FOUND)
        )

        with pytest.raises(HTTPException) as exc:
            await _get()

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        assert str(SKILL_ID) in exc.value.detail

    async def test_invalid_uuid_is_404(self):
        with pytest.raises(HTTPException) as exc:
            await _get(skill_id="not-a-uuid")

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND


class TestPutSkill:
    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            (NOT_FOUND, status.HTTP_404_NOT_FOUND),
            (NAME_TAKEN, status.HTTP_409_CONFLICT),
            (ValueError("Empty string"), status.HTTP_400_BAD_REQUEST),
            (RuntimeError("boom"), status.HTTP_500_INTERNAL_SERVER_ERROR),
        ],
    )
    async def test_maps_errors_to_status_codes(self, monkeypatch, error, expected):
        monkeypatch.setattr(
            endpoint, "update_user_skill_by_skill_id", AsyncMock(side_effect=error)
        )

        with pytest.raises(HTTPException) as exc:
            await _put()

        assert exc.value.status_code == expected
        assert exc.value.detail == str(error)

    async def test_unsupported_scope_is_404(self):
        with pytest.raises(HTTPException) as exc:
            await _put(scope="other")

        assert exc.value.status_code == status.HTTP_404_NOT_FOUND
        assert exc.value.detail == "Unsupported scope: 'other'"
