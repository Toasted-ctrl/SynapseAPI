from dataclasses import replace
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from openai.types.audio.transcription import (
    Transcription,
    UsageDuration,
    UsageTokens,
)

from database.provider_configurations import (
    ProviderKeyConfiguration,
    ProviderKeyRegistry,
)
from database.provider_records import ProviderNotFoundError
from providers.dataclasses import LangChainCon
from providers.openai.transcribe import (
    TranscriptionConfiguration,
    TranscriptionDurationMissingError,
    TranscriptionProviderNotConfiguredError,
    _get_transcription_configuration,
    get_transcription,
)

pytestmark = pytest.mark.asyncio

USER_ID = uuid4()
PROVIDER_ID = uuid4()

OPENAI = ProviderKeyConfiguration(
    id=PROVIDER_ID,
    name="OpenAI",
    base_url="https://api.openai.com/v1",
    langchain_con=LangChainCon.OPENAI,
    internal=False,
    requires_api_key=True,
    api_key_configured=True,
    encrypted_api_key="encrypted",
)

CONFIG = TranscriptionConfiguration(
    provider_id=PROVIDER_ID,
    encrypted_api_key="encrypted",
    model="gpt-transcribe",
    cost_per_minute=Decimal("0.0045"),
    pricing_currency_code="USD",
)


async def _configuration(providers: list[ProviderKeyConfiguration]):
    with patch(
        "providers.openai.transcribe.select_all_provider_configurations",
        AsyncMock(return_value=ProviderKeyRegistry(providers=providers)),
    ):
        return await _get_transcription_configuration(session=MagicMock())


async def test_configuration_uses_openai_key_and_set_model_and_price():
    assert await _configuration([OPENAI]) == CONFIG


async def test_configuration_without_openai_provider_raises():
    with pytest.raises(ProviderNotFoundError):
        await _configuration([replace(OPENAI, name="Anthropic")])


async def test_configuration_without_key_raises():
    no_key = replace(OPENAI, api_key_configured=False, encrypted_api_key=None)
    with pytest.raises(TranscriptionProviderNotConfiguredError):
        await _configuration([no_key])


def _client(transcription: Transcription) -> MagicMock:
    """An AsyncOpenAI stand-in whose transcriptions.create returns `transcription`."""
    client = MagicMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    client.audio.transcriptions.create = AsyncMock(return_value=transcription)
    return client


async def _transcribe(
    client: MagicMock,
    insert: AsyncMock,
    session: MagicMock,
    configuration: AsyncMock | None = None,
):
    configuration = configuration or AsyncMock(return_value=CONFIG)
    with (
        patch(
            "providers.openai.transcribe._get_transcription_configuration",
            configuration,
        ),
        patch("providers.openai.transcribe.decrypt", return_value="sk-test"),
        patch("providers.openai.transcribe.AsyncOpenAI", return_value=client) as ctor,
        patch(
            "providers.openai.transcribe.insert_transcription_record_by_user_id",
            insert,
        ),
    ):
        result = await get_transcription(
            session=session,
            user_id=USER_ID,
            audio=b"audio-bytes",
            filename="memo.m4a",
        )
    configuration.assert_awaited_once_with(session=session)
    ctor.assert_called_once_with(api_key="sk-test")
    return result


async def test_get_transcription_records_duration_and_cost():
    transcription = Transcription(
        text="Hello there.",
        usage=UsageDuration(seconds=90.1, type="duration"),
    )
    client = _client(transcription)
    record = MagicMock(transcription_cost_usd=Decimal("0.0067575"))
    insert = AsyncMock(return_value=record)
    session = MagicMock()

    result = await _transcribe(client, insert, session)

    assert result is record
    client.audio.transcriptions.create.assert_awaited_once_with(
        model="gpt-transcribe",
        file=("memo.m4a", b"audio-bytes"),
        response_format="json",
    )
    insert.assert_awaited_once_with(
        session=session,
        user_id=USER_ID,
        input="Hello there.",
        provider_id=PROVIDER_ID,
        model_id="gpt-transcribe",
        duration_seconds=Decimal("90.1"),
        cost_per_minute=Decimal("0.0045"),
        pricing_currency_code="USD",
    )


@pytest.mark.parametrize(
    "usage",
    [
        None,
        UsageTokens(input_tokens=10, output_tokens=5, total_tokens=15, type="tokens"),
    ],
)
async def test_get_transcription_without_duration_records_nothing(usage):
    client = _client(Transcription(text="Hello there.", usage=usage))
    insert = AsyncMock()

    with pytest.raises(TranscriptionDurationMissingError):
        await _transcribe(client, insert, MagicMock())

    insert.assert_not_awaited()


@pytest.mark.parametrize(
    "error",
    [
        ProviderNotFoundError(provider_name="OpenAI"),
        TranscriptionProviderNotConfiguredError(provider_name="OpenAI"),
    ],
)
async def test_get_transcription_without_configuration_calls_nothing(error):
    client = _client(Transcription(text="Hello there."))
    insert = AsyncMock()

    with pytest.raises(type(error)):
        await _transcribe(client, insert, MagicMock(), AsyncMock(side_effect=error))

    client.audio.transcriptions.create.assert_not_awaited()
    insert.assert_not_awaited()
