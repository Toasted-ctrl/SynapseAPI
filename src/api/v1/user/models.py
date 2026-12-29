from datetime import datetime
from decimal import Decimal
from uuid import UUID

from pydantic import BaseModel


class AuthenticatedUserRead(BaseModel):
    user_id: UUID
    first_name: str
    last_name: str
    email: str
    is_admin: bool
    is_super_admin: bool
    has_transcription_access: bool


class UserSpendUsageRead(BaseModel):
    from_date: datetime
    to_date: datetime
    period: str
    total_spend_usd: Decimal
    token_spend_usd: Decimal
    input_token_count: int
    cache_read_token_count: int
    output_token_count: int
    total_token_count: int
    transcription_duration_seconds: Decimal
    transcription_spend_usd: Decimal


class UserSpendLimitRead(BaseModel):
    spend_limit_usd: Decimal
    has_limit: bool


class UserSpendRead(BaseModel):
    user_id: UUID
    usage: UserSpendUsageRead
    limit: UserSpendLimitRead
