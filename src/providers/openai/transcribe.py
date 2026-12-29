from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID

from openai import AsyncOpenAI
from openai.types.audio.transcription import UsageDuration
from sqlalchemy.ext.asyncio import AsyncSession

from core.logging import get_logger
from database.provider_configurations import select_all_provider_configurations
from database.provider_records import ProviderNotFoundError
from database.transcription import (
    TranscriptionRecord,
    insert_transcription_record_by_user_id,
)
from security.encryption import decrypt

log = get_logger()

# The Provider, model and price used for every transcription. Change them here to
# move transcription to another OpenAI model. The client uses the SDK's default
# base URL, so another Provider would also need its base_url passed in.
TRANSCRIPTION_PROVIDER_NAME = "OpenAI"
TRANSCRIPTION_MODEL = "gpt-transcribe"
TRANSCRIPTION_COST_PER_MINUTE = Decimal("0.0045")
TRANSCRIPTION_PRICING_CURRENCY = "USD"


class TranscriptionProviderNotConfiguredError(Exception):
    """Raised when the transcription Provider has no unexpired API key."""

    def __init__(self, provider_name: str):
        self.provider_name = provider_name
        super().__init__(
            f"Provider '{provider_name}' has no API key configured for transcription"
        )


class TranscriptionDurationMissingError(Exception):
    """Raised when the Provider does not report the audio duration, so the cost of
    the transcription cannot be calculated."""

    def __init__(self, model: str):
        self.model = model
        super().__init__(f"No duration usage was returned for model {model}")


@dataclass(frozen=True)
class TranscriptionConfiguration:
    """Everything needed to run and record a transcription."""

    provider_id: UUID
    encrypted_api_key: str
    model: str
    cost_per_minute: Decimal
    pricing_currency_code: str


async def _get_transcription_configuration(
    session: AsyncSession,
) -> TranscriptionConfiguration:
    """Looks up the transcription Provider and its key, and combines them with the
    model and price set in this module.

    Raises:
        ProviderNotFoundError: If the Provider does not exist or is inactive.
        TranscriptionProviderNotConfiguredError: If the Provider has no
            unexpired API key.
    """
    registry = await select_all_provider_configurations(session=session)
    if TRANSCRIPTION_PROVIDER_NAME not in registry:
        raise ProviderNotFoundError(provider_name=TRANSCRIPTION_PROVIDER_NAME)
    provider = registry[TRANSCRIPTION_PROVIDER_NAME]
    if provider.encrypted_api_key is None:
        raise TranscriptionProviderNotConfiguredError(
            provider_name=TRANSCRIPTION_PROVIDER_NAME
        )
    return TranscriptionConfiguration(
        provider_id=provider.id,
        encrypted_api_key=provider.encrypted_api_key,
        model=TRANSCRIPTION_MODEL,
        cost_per_minute=TRANSCRIPTION_COST_PER_MINUTE,
        pricing_currency_code=TRANSCRIPTION_PRICING_CURRENCY,
    )


async def get_transcription(
    session: AsyncSession,
    user_id: UUID,
    audio: bytes,
    filename: str,
) -> TranscriptionRecord:
    """Transcribes the audio and records the transcription.

    The Provider, key, model and price come from _get_transcription_configuration,
    which runs before the request. The filename must carry the audio's extension
    (e.g. "memo.m4a"), as the Provider uses it to detect the format. The cost is
    the reported audio duration at the configured per-minute price. The record and
    its usage are flushed but not committed; committing `session` is up to the
    caller, as is checking that the User has transcription access.

    Raises:
        ProviderNotFoundError: If the transcription Provider does not exist or is
            inactive. The Provider is not called in that case.
        TranscriptionProviderNotConfiguredError: If the Provider has no unexpired
            API key. The Provider is not called in that case.
        openai.APIError: If the request to the Provider fails.
        TranscriptionDurationMissingError: If the Provider does not report the
            audio duration. Nothing is recorded in that case.
    """
    config = await _get_transcription_configuration(session=session)
    async with AsyncOpenAI(api_key=decrypt(content=config.encrypted_api_key)) as client:
        transcription = await client.audio.transcriptions.create(
            model=config.model,
            file=(filename, audio),
            response_format="json",
        )

    if not isinstance(transcription.usage, UsageDuration):
        log.warning(
            f"Transcription with {config.model} returned usage "
            f"{transcription.usage!r} instead of a duration; not recorded."
        )
        raise TranscriptionDurationMissingError(model=config.model)

    # Via str, so the float's binary representation does not leak into the Decimal.
    duration_seconds = Decimal(str(transcription.usage.seconds))
    record = await insert_transcription_record_by_user_id(
        session=session,
        user_id=user_id,
        input=transcription.text,
        provider_id=config.provider_id,
        model_id=config.model,
        duration_seconds=duration_seconds,
        cost_per_minute=config.cost_per_minute,
        pricing_currency_code=config.pricing_currency_code,
    )
    log.debug(
        f"Transcribed {duration_seconds}s of audio ({config.pricing_currency_code} "
        f"{config.cost_per_minute}/min, USD {record.transcription_cost_usd}) "
        f"with {config.model}."
    )
    return record
