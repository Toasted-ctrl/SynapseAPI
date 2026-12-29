from pathlib import PurePath

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from openai import APIConnectionError, APIStatusError, APITimeoutError, BadRequestError
from sqlalchemy.ext.asyncio import AsyncSession

from auth.user import authorize_transcription_user
from core.logging import get_logger
from database.provider_records import ProviderNotFoundError
from database.session import get_db_session
from database.user import UserIdentity
from providers.openai.transcribe import (
    TranscriptionDurationMissingError,
    TranscriptionProviderNotConfiguredError,
    get_transcription,
)

from .helpers import resolve_user_spend
from .models import TranscriptionRead

log = get_logger()

router = APIRouter()

MAX_AUDIO_BYTES = 5 * 1024 * 1024

# The formats the transcription Provider accepts, recognised by file extension.
SUPPORTED_AUDIO_EXTENSIONS = frozenset(
    {".flac", ".m4a", ".mp3", ".mp4", ".mpeg", ".mpga", ".ogg", ".wav", ".webm"}
)


async def _read_audio(file: UploadFile) -> tuple[bytes, str]:
    """Returns the uploaded audio and its filename, after checking that the file has
    a supported extension and is neither empty nor larger than MAX_AUDIO_BYTES."""
    filename = file.filename or ""
    if PurePath(filename).suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Unsupported audio format. Use a file ending in one of: "
            f"{', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}",
        )
    # One byte over the limit is enough to know the file is too large.
    audio = await file.read(MAX_AUDIO_BYTES + 1)
    if len(audio) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Audio file is larger than {MAX_AUDIO_BYTES // (1024 * 1024)} MB",
        )
    if not audio:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Audio file is empty"
        )
    return audio, filename


@router.post(
    "/inference/transcription",
    tags=["Inference / Transcription"],
    response_model=TranscriptionRead,
    description="Transcribes an uploaded audio file of at most 5 MB, sent as "
    "multipart/form-data in the 'file' field. Requires transcription access.",
    responses={
        status.HTTP_400_BAD_REQUEST: {
            "description": "Audio file is empty, or the provider could not process it."
        },
        status.HTTP_403_FORBIDDEN: {"description": "User has no transcription access."},
        status.HTTP_413_CONTENT_TOO_LARGE: {
            "description": "Audio file is larger than 5 MB."
        },
        status.HTTP_415_UNSUPPORTED_MEDIA_TYPE: {
            "description": "Audio file has an unsupported format."
        },
        status.HTTP_429_TOO_MANY_REQUESTS: {"description": "Spend limit reached."},
        status.HTTP_502_BAD_GATEWAY: {
            "description": "Provider rejected the request or returned no duration."
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "description": "Transcription is not configured, or the provider is "
            "unreachable."
        },
        status.HTTP_504_GATEWAY_TIMEOUT: {
            "description": "Provider did not respond in time."
        },
    },
)
async def create_transcription(
    file: UploadFile = File(description="The audio file to transcribe."),
    user: UserIdentity = Depends(authorize_transcription_user),
    session: AsyncSession = Depends(get_db_session),
) -> TranscriptionRead:
    await resolve_user_spend(session=session, user_id=user.user_id)
    audio, filename = await _read_audio(file)

    try:
        record = await get_transcription(
            session=session, user_id=user.user_id, audio=audio, filename=filename
        )
    except (ProviderNotFoundError, TranscriptionProviderNotConfiguredError) as e:
        log.error(f"Transcription is not available: {e!s}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Transcription is not available. Please contact your administrator.",
        )
    except APITimeoutError:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail="Provider did not respond in time",
        )
    except APIConnectionError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to connect to Provider",
        )
    except BadRequestError as e:
        log.info(f"Provider could not transcribe {filename!r}: {e.message}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provider could not transcribe the audio file",
        )
    except APIStatusError as e:
        log.warning(
            f"Provider rejected transcription request ({e.status_code}): {e.message}"
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Provider rejected the request with status {e.status_code}",
        )
    except TranscriptionDurationMissingError:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Provider did not report the audio duration",
        )

    return TranscriptionRead(
        transcription_id=record.transcription_id,
        transcribed_text=record.transcribed_text,
        transcription_cost_usd=record.transcription_cost_usd,
    )
