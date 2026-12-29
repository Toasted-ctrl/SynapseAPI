from datetime import datetime
from decimal import Decimal
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, Field


class UserSpendLimitCreate(BaseModel):
    spend_limit_usd: Annotated[
        Decimal,
        Field(ge=0, description="Maximum allowed spend in USD."),
    ]
    has_limit: Annotated[
        bool, Field(description="Whether the spend limit is enforced for the User.")
    ] = True


class UserSpendLimitUpdate(BaseModel):
    """Fields to change on a User's spend limit. Omitted fields are left unchanged."""

    spend_limit_usd: Annotated[
        Decimal | None,
        Field(ge=0, description="Maximum allowed spend in USD."),
    ] = None
    has_limit: Annotated[
        bool | None,
        Field(description="Whether the spend limit is enforced for the User."),
    ] = None


class UserSpendLimitRead(BaseModel):
    user_id: Annotated[UUID, Field(description="ID of the User.")]
    spend_limit_usd: Annotated[
        Decimal, Field(description="Maximum allowed spend in USD.")
    ]
    has_limit: Annotated[
        bool, Field(description="Whether the spend limit is enforced for the User.")
    ]


class ModelUsageSummaryRead(BaseModel):
    model_uuid: Annotated[UUID, Field(description="ID of the ProviderModel.")]
    model_name: Annotated[str, Field(description="Name of the ProviderModel.")]
    provider_name: Annotated[str, Field(description="Name of the Provider.")]
    total_spend_usd: Annotated[
        Decimal, Field(description="Total spend in USD for this model in the period.")
    ]
    input_token_count: Annotated[
        int, Field(description="Total input tokens consumed in the period.")
    ]
    cache_read_token_count: Annotated[
        int, Field(description="Total cache read tokens consumed in the period.")
    ]
    output_token_count: Annotated[
        int, Field(description="Total output tokens consumed in the period.")
    ]
    total_token_count: Annotated[
        int, Field(description="Sum of input, cache read, and output tokens.")
    ]


class TranscriptionUsageSummaryRead(BaseModel):
    provider_id: Annotated[UUID, Field(description="ID of the Provider.")]
    provider_name: Annotated[str, Field(description="Name of the Provider.")]
    model_id: Annotated[str, Field(description="Name of the transcription model.")]
    transcription_count: Annotated[
        int, Field(description="Number of transcriptions in the period.")
    ]
    total_duration_seconds: Annotated[
        Decimal, Field(description="Total audio duration transcribed, in seconds.")
    ]
    total_spend_usd: Annotated[
        Decimal, Field(description="Total spend in USD for this model in the period.")
    ]


class AggregateSpendSummaryRead(BaseModel):
    from_date: Annotated[
        datetime, Field(description="Start of the period (inclusive).")
    ]
    to_date: Annotated[datetime, Field(description="End of the period (exclusive).")]
    period: Annotated[str, Field(description="The requested SpendPeriod.")]
    total_spend_usd: Annotated[
        Decimal,
        Field(
            description="Total spend in USD: token_spend_usd plus "
            "transcription_spend_usd."
        ),
    ]
    token_spend_usd: Annotated[
        Decimal, Field(description="Spend in USD on tokens, across all models.")
    ]
    total_token_count: Annotated[
        int, Field(description="Total tokens across all models.")
    ]
    transcription_duration_seconds: Annotated[
        Decimal, Field(description="Total audio duration transcribed, in seconds.")
    ]
    transcription_spend_usd: Annotated[
        Decimal,
        Field(description="Spend in USD on transcriptions."),
    ]
    models: Annotated[
        list[ModelUsageSummaryRead],
        Field(
            description="Per-model usage breakdown, ordered by total spend descending."
        ),
    ]
    transcriptions: Annotated[
        list[TranscriptionUsageSummaryRead],
        Field(
            description="Per-model transcription breakdown, ordered by total spend "
            "descending."
        ),
    ]


class SpendLimitRead(BaseModel):
    spend_limit_usd: Annotated[
        Decimal, Field(description="Maximum allowed spend in USD.")
    ]
    has_limit: Annotated[
        bool, Field(description="Whether the spend limit is enforced for the User.")
    ]


class UserSpendSummaryRead(AggregateSpendSummaryRead):
    user_id: Annotated[UUID, Field(description="ID of the User.")]
    limit: Annotated[
        SpendLimitRead, Field(description="The User's current spend limit.")
    ]
