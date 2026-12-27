"""Endpoint that follows the Open Responses standard, so existing clients can use it.

See https://www.openresponses.org/specification (version 2026-04-24).
"""

import json
import time
from collections.abc import AsyncGenerator
from contextlib import nullcontext
from dataclasses import dataclass
from uuid import UUID

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import BaseMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.inference.helpers import (
    get_provider_configuration,
    open_checkpointer,
    resolve_user_spend,
)
from auth.user import authenticate_bearer_user
from core.logging import get_logger
from core.model_types import ModelType
from database.message_run_content import insert_message_run_content
from database.message_threads import insert_message_thread
from database.provider_configurations import select_all_provider_configurations
from database.provider_models import select_provider_model_uuid_by_model_id
from database.session import get_db_session
from database.user import UserIdentity
from inference.agent import RunUsageHandler, build_agent_model, stream_agent_messages
from inference.open_responses.messages import (
    InvalidInputError,
    to_messages,
    validate_messages,
)
from inference.open_responses.middleware import OpenResponsesMiddleware
from inference.open_responses.stream import Event, ResponseStream
from providers.dataclasses import LangChainCon
from tools.get_tools import get_agent_tools

from .errors import OpenResponsesError, OpenResponsesRoute, to_open_responses_error
from .helpers import (
    build_model_settings,
    reject_unsupported,
    resolve_response_settings,
    select_previous_messages,
    select_tools,
    to_response_id,
)
from .models import (
    ErrorRead,
    FunctionTool,
    JsonSchemaFormat,
    ResponseCreate,
    ResponseRead,
)

router = APIRouter(route_class=OpenResponsesRoute)

log = get_logger()

# The LangChain integrations that download image and file URLs on this server (Google),
# or don't support them (Ollama), instead of passing them on to the Provider
CONS_WITHOUT_REMOTE_URLS = (LangChainCon.GOOGLE, LangChainCon.OLLAMA)


@dataclass(frozen=True)
class _Run:
    """Everything needed to run the agent for one response."""

    session: AsyncSession
    agent: CompiledStateGraph
    messages: list[BaseMessage]
    stream: ResponseStream
    usage: RunUsageHandler
    run_id: UUID
    thread_id: UUID
    user_id: UUID
    model_uuid: UUID


async def _prepare_run(
    payload: ResponseCreate, session: AsyncSession, user_id: UUID
) -> _Run:
    """Validates the request and registers the run. Done before streaming starts, so
    an invalid request gets a real HTTP status."""
    reject_unsupported(payload)
    await resolve_user_spend(session=session, user_id=user_id)
    registry = await select_all_provider_configurations(session=session)
    settings = await resolve_response_settings(
        payload=payload, registry=registry, session=session, user_id=user_id
    )
    prov = await get_provider_configuration(
        provider_registry=registry,
        settings=settings,
        model_type=ModelType.CHAT_COMPLETION,
    )
    model_settings = build_model_settings(
        payload=payload,
        langchain_con=prov.langchain_con,
        use_responses_api=prov.use_responses_api,
    )

    messages: list[BaseMessage] = []
    if payload.previous_response_id:
        messages += await select_previous_messages(
            session=session,
            user_id=user_id,
            previous_response_id=payload.previous_response_id,
        )
    try:
        messages += to_messages(payload.input)
        validate_messages(
            messages,
            allow_remote_urls=prov.langchain_con not in CONS_WITHOUT_REMOTE_URLS,
        )
    except InvalidInputError as e:
        raise OpenResponsesError(str(e), param="input") from e

    tools = select_tools(
        payload=payload,
        server_tools=await get_agent_tools(
            mcp_ids=settings.tools.mcp_ids,
            session=session,
            web_search=settings.tools.web_search,
            user_vs_files=settings.tools.user_vs_files,
            user_vs_memories=settings.tools.user_vs_memories,
            user_vs_skills=settings.tools.user_vs_skills,
            user_id=user_id,
        ),
    )
    parameters = settings.model.parameters
    agent = build_agent_model(
        langchain_con=prov.langchain_con,
        model=settings.model.name,
        base_url=prov.base_url,
        temperature=parameters.temperature,
        top_k=parameters.top_k,
        top_p=parameters.top_p,
        max_output_tokens=parameters.max_output_tokens,
        encrypted_api_key=prov.encrypted_api_key,
        tools=tools.server_tools,
        system_prompt=settings.system_prompt,
        use_responses_api=prov.use_responses_api,
        extra_middleware=[
            OpenResponsesMiddleware(
                client_tools=tools.client_tools,
                tool_choice=tools.forced,
                model_settings=model_settings.model,
                tool_settings=model_settings.tools,
            )
        ],
    )

    model_uuid = await select_provider_model_uuid_by_model_id(
        session=session,
        provider_name=settings.model.provider,
        model_id=settings.model.name,
    )
    # Every response gets its own thread with the full context, so continuing from a
    # response never changes it, and it can be continued more than once.
    thread_id = await insert_message_thread(session=session, user_id=user_id)
    run_id = await insert_message_run_content(
        session=session, thread_id=thread_id, user_id=user_id
    )

    response = ResponseRead(
        id=to_response_id(run_id),
        created_at=int(time.time()),
        model=payload.model,
        previous_response_id=payload.previous_response_id,
        instructions=payload.instructions,
        # strict is not passed on to the Providers
        tools=[
            t.model_copy(update={"strict": False}) if isinstance(t, FunctionTool) else t
            for t in payload.tools or []
        ],
        tool_choice=payload.tool_choice or "auto",
        parallel_tool_calls=model_settings.parallel_tool_calls,
        reasoning=model_settings.reasoning,
        presence_penalty=payload.presence_penalty or 0.0,
        frequency_penalty=payload.frequency_penalty or 0.0,
        max_output_tokens=parameters.max_output_tokens,
        store=payload.store is not False,
        metadata=payload.metadata or {},
        safety_identifier=payload.safety_identifier,
        prompt_cache_key=payload.prompt_cache_key,
    )
    if parameters.temperature is not None:
        response.temperature = parameters.temperature
    if parameters.top_p is not None:
        response.top_p = parameters.top_p
    if payload.text and isinstance(payload.text.format, JsonSchemaFormat):
        response.text = {
            "format": {
                "type": "json_schema",
                "name": payload.text.format.name,
                "description": payload.text.format.description,
                # The standard only allows null here, the schema itself isn't returned
                "schema": None,
                "strict": bool(payload.text.format.strict),
            }
        }

    return _Run(
        session=session,
        agent=agent,
        messages=messages,
        stream=ResponseStream(
            response=response,
            client_tool_names=[t.name for t in tools.client_tools],
        ),
        usage=RunUsageHandler(),
        run_id=run_id,
        thread_id=thread_id,
        user_id=user_id,
        model_uuid=model_uuid,
    )


async def _run_events(run: _Run) -> AsyncGenerator[Event]:
    """Runs the agent, yielding the events of the response."""
    for event in run.stream.start():
        yield event

    async with (
        open_checkpointer() if run.stream.response.store else nullcontext()
    ) as checkpointer:
        async for message, metadata in stream_agent_messages(
            session=run.session,
            agent=run.agent.copy(update={"checkpointer": checkpointer}),
            agent_input={"messages": run.messages},
            run_id=run.run_id,
            thread_id=run.thread_id,
            user_id=run.user_id,
            model_uuid=run.model_uuid,
            usage_handler=run.usage,
        ):
            for event in run.stream.add_message(message, metadata):
                yield event

    # The session is otherwise only committed after the client got the last event, and
    # its next request could then arrive before this response can be found.
    await run.session.commit()
    for event in run.stream.finish(run.usage.usage):
        yield event


async def _sse(run: _Run) -> AsyncGenerator[str]:
    """Returns the events as Server-Sent Events. Headers are already sent, so an error
    ends the stream with an 'error' and a 'response.failed' event."""

    def encode(event: Event) -> str:
        return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"

    try:
        async for event in _run_events(run):
            yield encode(event)
    except Exception as e:
        error = to_open_responses_error(e).detail
        for event in run.stream.fail(error, run.usage.usage):
            yield encode(event)


@router.post(
    "/responses",
    tags=["Inference / Open Responses"],
    response_model=ResponseRead,
    responses={
        200: {
            "description": "The response, or its events if stream is true.",
            "content": {"text/event-stream": {}},
        },
        "4XX": {"model": ErrorRead},
        "5XX": {"model": ErrorRead},
    },
    description=(
        "Creates a response from a model or a stored conversational Agent, following "
        "the [Open Responses](https://www.openresponses.org) standard. Accepts the API "
        "key as a Bearer token or in the X-API-Key header."
    ),
)
async def create_response(
    payload: ResponseCreate,
    user: UserIdentity = Depends(authenticate_bearer_user),
    session: AsyncSession = Depends(get_db_session),
) -> JSONResponse | StreamingResponse:
    run = await _prepare_run(payload=payload, session=session, user_id=user.user_id)
    if payload.stream:
        return StreamingResponse(
            _sse(run),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    async for _ in _run_events(run):
        pass
    return JSONResponse(run.stream.response.model_dump(mode="json"))
