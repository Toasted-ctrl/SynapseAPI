from dataclasses import asdict
from decimal import Decimal

from database.user_usage import ModelUsageSummary

from .models import ModelUsageSummaryRead


def summarise_model_usage(
    usage: list[ModelUsageSummary],
) -> tuple[list[ModelUsageSummaryRead], Decimal, int]:
    """Converts per-model usage into response models ordered by total spend
    descending, and returns them with the summed total spend and token count."""
    models = [
        ModelUsageSummaryRead(**asdict(u))
        for u in sorted(usage, key=lambda u: u.total_spend_usd, reverse=True)
    ]
    total_spend_usd = sum((u.total_spend_usd for u in usage), Decimal("0"))
    total_token_count = sum(u.total_token_count for u in usage)
    return models, total_spend_usd, total_token_count
