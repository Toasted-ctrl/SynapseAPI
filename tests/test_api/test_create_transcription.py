import uuid
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import httpx
import httpx2
import pytest
from fastapi import FastAPI, HTTPException, status
from openai import (
    APIConnectionError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
)

from api.v1.inference import v1_create_transcription as endpoint
from auth.user import authenticate_bearer_user
from database.provider_records import ProviderNotFoundError
from database.session import get_db_session
from database.transcription import TranscriptionRecord, TranscriptionUserAccessError
from database.user import UserIdentity
from providers.openai.transcribe import (
    TranscriptionDurationMissingError,
    TranscriptionProviderNotConfiguredError,
)

pytestmark = pytest.mark.asyncio

USER = UserIdentity(
    user_id=uuid.uuid4(), person_id=uuid.uuid4(), client_id=uuid.uuid4()
)
RECORD = TranscriptionRecord(
    transcription_id=uuid.uuid4(),
    transcribed_text="Hello there.",
    transcription_cost_usd=Decimal("0.00675"),
    pricing_currency_code="USD",
    exchange_rate_usd=Decimal(1),
)
OPENAI_REQUEST = httpx2.Request(
    "POST", "https://api.openai.com/v1/audio/transcriptions"
)


def _status_error(cls, code: int):
    return cls(
        "error",
        response=httpx2.Response(code, request=OPENAI_REQUEST),
        body=None,
    )


class TestCreateTranscription:
    @pytest.fixture(autouse=True)
    def setup(self, monkeypatch):
        self.session = MagicMock()
        self.has_access = AsyncMock(return_value=USER.user_id)
        self.resolve_spend = AsyncMock(return_value=None)
        self.transcribe = AsyncMock(return_value=RECORD)
        monkeypatch.setattr(
            "auth.user.select_user_transcription_access_by_user_id", self.has_access
        )
        monkeypatch.setattr(endpoint, "resolve_user_spend", self.resolve_spend)
        monkeypatch.setattr(endpoint, "get_transcription", self.transcribe)

        app = FastAPI()
        app.include_router(endpoint.router, prefix="/api/v1")
        app.dependency_overrides[get_db_session] = lambda: self.session
        app.dependency_overrides[authenticate_bearer_user] = lambda: USER
        self.transport = httpx.ASGITransport(app=app)

    async def post(
        self, content: bytes = b"audio", filename: str = "memo.m4a"
    ) -> httpx.Response:
        async with httpx.AsyncClient(
            transport=self.transport, base_url="http://test"
        ) as client:
            return await client.post(
                "/api/v1/inference/transcription",
                files={"file": (filename, content, "audio/mp4")},
            )

    async def test_returns_transcription(self):
        response = await self.post()

        assert response.status_code == status.HTTP_200_OK, response.text
        assert response.json() == {
            "transcription_id": str(RECORD.transcription_id),
            "transcribed_text": "Hello there.",
            "transcription_cost_usd": "0.00675",
        }
        self.resolve_spend.assert_awaited_once_with(
            session=self.session, user_id=USER.user_id
        )
        self.transcribe.assert_awaited_once_with(
            session=self.session,
            user_id=USER.user_id,
            audio=b"audio",
            filename="memo.m4a",
        )

    async def test_accepts_file_of_exactly_max_size(self):
        audio = b"a" * endpoint.MAX_AUDIO_BYTES

        response = await self.post(content=audio)

        assert response.status_code == status.HTTP_200_OK, response.text
        assert self.transcribe.await_args.kwargs["audio"] == audio

    async def test_rejects_user_without_transcription_access(self):
        self.has_access.side_effect = TranscriptionUserAccessError(user_id=USER.user_id)

        response = await self.post()

        assert response.status_code == status.HTTP_403_FORBIDDEN
        self.transcribe.assert_not_awaited()

    async def test_rejects_user_over_spend_limit(self):
        self.resolve_spend.side_effect = HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="limit"
        )

        response = await self.post()

        assert response.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        self.transcribe.assert_not_awaited()

    async def test_rejects_file_over_max_size(self):
        response = await self.post(content=b"a" * (endpoint.MAX_AUDIO_BYTES + 1))

        assert response.status_code == status.HTTP_413_CONTENT_TOO_LARGE
        assert response.json()["detail"] == "Audio file is larger than 5 MB"
        self.transcribe.assert_not_awaited()

    async def test_rejects_empty_file(self):
        response = await self.post(content=b"")

        assert response.status_code == status.HTTP_400_BAD_REQUEST
        self.transcribe.assert_not_awaited()

    @pytest.mark.parametrize("filename", ["notes.txt", "memo", "archive.m4a.zip"])
    async def test_rejects_unsupported_extension(self, filename):
        response = await self.post(filename=filename)

        assert response.status_code == status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
        self.transcribe.assert_not_awaited()

    async def test_accepts_uppercase_extension(self):
        response = await self.post(filename="MEMO.WAV")

        assert response.status_code == status.HTTP_200_OK, response.text

    async def test_rejects_request_without_file(self):
        async with httpx.AsyncClient(
            transport=self.transport, base_url="http://test"
        ) as client:
            response = await client.post("/api/v1/inference/transcription")

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
        self.transcribe.assert_not_awaited()

    @pytest.mark.parametrize(
        ("error", "expected"),
        [
            (
                ProviderNotFoundError(provider_name="OpenAI"),
                status.HTTP_503_SERVICE_UNAVAILABLE,
            ),
            (
                TranscriptionProviderNotConfiguredError(provider_name="OpenAI"),
                status.HTTP_503_SERVICE_UNAVAILABLE,
            ),
            (
                APIConnectionError(request=OPENAI_REQUEST),
                status.HTTP_503_SERVICE_UNAVAILABLE,
            ),
            (APITimeoutError(request=OPENAI_REQUEST), status.HTTP_504_GATEWAY_TIMEOUT),
            (_status_error(BadRequestError, 400), status.HTTP_400_BAD_REQUEST),
            (_status_error(InternalServerError, 500), status.HTTP_502_BAD_GATEWAY),
            (
                TranscriptionDurationMissingError(model="gpt-transcribe"),
                status.HTTP_502_BAD_GATEWAY,
            ),
        ],
    )
    async def test_maps_transcription_errors(self, error, expected):
        self.transcribe.side_effect = error

        response = await self.post()

        assert response.status_code == expected
