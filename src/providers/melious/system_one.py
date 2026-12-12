from typing import Any
from uuid import UUID

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.playground.models import (
    ChoiceQuestion,
    DecisionQuestion,
    NoulQuestion,
    ScoreQuestion,
)
from core.logging import get_logger
from database.message_run_content import insert_message_run_content
from database.message_run_usage import insert_message_run_usage
from security.encryption import decrypt

log = get_logger()

# A decision can take a lot longer than httpx's 5 second default.
DECISION_TIMEOUT = httpx.Timeout(60.0, connect=10.0)


def _to_question(question: DecisionQuestion) -> dict[str, Any]:
    """Translates a stored question into the shape the System One endpoint expects."""
    body: dict[str, Any] = {
        "type": question.type,
        "instructions": question.instructions,
    }
    match question:
        case ChoiceQuestion():
            # Options are stored without descriptions, so the name doubles as one.
            body["criteria"] = {option: option for option in question.options}
        case ScoreQuestion():
            body["legend"] = question.legend
        case NoulQuestion():
            pass
    return body


async def get_decision(
    base_url: str,
    encrypted_api_key: str,
    model: str,
    state: str,
    questions: list[DecisionQuestion],
    model_uuid: UUID,
    user_id: UUID,
    thread_id: UUID,
    session: AsyncSession,
) -> dict[str, dict[str, Any]]:
    """Requests a non-streaming decision and returns its answers keyed by question name.

    Also records the run in the database: a message run is inserted into
    `thread_id` before the request, and once the provider responds, its input
    token usage is priced against `model_uuid` and stored for that run. Only
    input tokens are reported by System One, so cache-read and output counts are
    stored as 0. Both inserts are flushed but not committed; committing
    `session` is up to the caller.

    Raises httpx.HTTPStatusError if the provider rejects the request. The run
    row has already been inserted at that point, but no usage is recorded."""

    run_id: UUID = await insert_message_run_content(
        session=session, thread_id=thread_id, user_id=user_id
    )
    async with httpx.AsyncClient(base_url=base_url, timeout=DECISION_TIMEOUT) as client:
        response = await client.post(
            "/systemone",
            headers={"Authorization": f"Bearer {decrypt(encrypted_api_key)}"},
            json={
                "model": model,
                "state": state,
                "questions": {q.name: _to_question(q) for q in questions},
            },
        )
        response.raise_for_status()
    d = response.json()
    t = d["usage"]["input_tokens"]
    u = await insert_message_run_usage(
        session=session,
        input_token_count=t,
        cache_read_token_count=0,
        output_token_count=0,
        run_id=run_id,
        thread_id=thread_id,
        user_id=user_id,
        model_uuid=model_uuid,
    )
    log.debug(
        f"Used {t} input tokens (USD {u.total_cost_usd}) with Decision Model {model}."
    )
    return d["answers"]
