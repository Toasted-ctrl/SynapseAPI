from collections.abc import AsyncGenerator, Sequence
from typing import Any, Literal, TypedDict
from uuid import UUID

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage
from langchain_core.messages.ai import UsageMetadata, add_usage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Interrupt
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.inference.models import ClientToolCreate, ToolResultCreate
from core.langfuse import langfuse_handler
from core.logging import get_logger
from database.message_run_content import insert_message_run_content
from database.message_run_usage import insert_message_run_usage
from providers.dataclasses import LangChainCon
from providers.llm import build_llm
from tools.client_tools import ClientToolCall, ClientToolResult, ClientToolsMiddleware

log = get_logger()


# TODO: Create tests for all functions here.


@wrap_tool_call
async def _tool_errors_to_model(request, handler):
    """Returns any tool exception (e.g. MCP protocol/transport errors) to the model
    as an error ToolMessage, instead of letting it abort the whole agent run."""
    try:
        return await handler(request)
    except GraphBubbleUp:
        # LangGraph control flow (interrupts etc.), must propagate.
        raise
    except Exception as e:
        tool_name = request.tool_call["name"]
        log.warning(f"Tool '{tool_name}' raised an error: {e!r}.")
        return ToolMessage(
            content=f"Tool '{tool_name}' failed with error: {e}",
            name=tool_name,
            tool_call_id=request.tool_call["id"],
            status="error",
        )


def _without_empty_text(message: BaseMessage) -> BaseMessage:
    """Returns the message without blank str items in its list content.

    When a model returns thinking that wasn't requested, langchain_anthropic streams
    the reply as str chunks mixed with a thinking block, which merge into content
    like ["", {"type": "thinking", ...}, "text"]. Replaying that "" sends an empty
    text block, which Anthropic rejects with a 400.
    """
    if not isinstance(message, AIMessage) or not isinstance(message.content, list):
        return message
    content = [
        block
        for block in message.content
        if not (isinstance(block, str) and not block.strip())
    ]
    if len(content) == len(message.content):
        return message
    return message.model_copy(update={"content": content})


@wrap_model_call
async def _drop_empty_text_blocks(request, handler):
    """Removes blank text from stored AI messages before every model call.

    Only the request is changed, not the checkpoint, so threads that already
    contain such messages work again.
    """
    messages = [_without_empty_text(m) for m in request.messages]
    return await handler(request.override(messages=messages))


def build_agent_model(
    langchain_con: LangChainCon,
    model: str,
    base_url: str,
    temperature: float | None,
    top_k: int | None,
    top_p: float | None,
    encrypted_api_key: str | None,
    tools: list,
    max_output_tokens: int | None = None,
    system_prompt: str | None = None,
    stop_sequence: list[str] | None = None,
    checkpointer: AsyncPostgresSaver | None = None,
    client_tools: list[ClientToolCreate] | None = None,
    use_responses_api: bool = False,
    extra_middleware: Sequence[AgentMiddleware] = (),
) -> CompiledStateGraph:
    llm = build_llm(
        langchain_con=langchain_con,
        model=model,
        base_url=base_url,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_output_tokens=max_output_tokens,
        encrypted_api_key=encrypted_api_key,
        stop_sequence=stop_sequence,
        use_responses_api=use_responses_api,
    )

    # First in the list is the outermost layer, so _tool_errors_to_model sees (and
    # passes on) the interrupts of client tool calls.
    middleware: list[AgentMiddleware] = [_drop_empty_text_blocks, _tool_errors_to_model]
    if client_tools:
        middleware.append(ClientToolsMiddleware(client_tools))
    middleware.extend(extra_middleware)
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
        checkpointer=checkpointer,
        middleware=middleware,
    )
    log.debug(f"Created CompiledStateGraph with Model {model}.")
    return agent


class RunUsageHandler(BaseCallbackHandler):
    """Sums the token usage of every model call in one agent run.

    on_llm_end fires once per model call (each tool loop iteration), with the usage
    of that call only, both for ainvoke and for streamed calls (chunks merged).
    """

    # Run in the event loop instead of a thread executor, summing is cheap.
    run_inline = True

    def __init__(self) -> None:
        super().__init__()
        self.usage: UsageMetadata | None = None

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                if not isinstance(generation, ChatGeneration):
                    continue
                message = generation.message
                if isinstance(message, AIMessage) and message.usage_metadata:
                    self.usage = add_usage(self.usage, message.usage_metadata)


async def _record_run_usage(
    session: AsyncSession,
    usage: UsageMetadata | None,
    run_id: UUID,
    thread_id: UUID,
    user_id: UUID,
    model_uuid: UUID,
) -> None:
    usage = usage or {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    # input_tokens includes the cached tokens, which are priced separately.
    cache_read = (usage.get("input_token_details") or {}).get("cache_read") or 0
    input_tokens = usage.get("input_tokens", 0) - cache_read
    output_tokens = usage.get("output_tokens", 0)
    log.debug(
        f"Run {run_id} usage: input={input_tokens}, cache_read={cache_read}, "
        f"output={output_tokens}, total={usage.get('total_tokens', 0)}."
    )
    await insert_message_run_usage(
        session=session,
        input_token_count=input_tokens,
        cache_read_token_count=cache_read,
        output_token_count=output_tokens,
        run_id=run_id,
        thread_id=thread_id,
        user_id=user_id,
        model_uuid=model_uuid,
    )


def _run_config(
    thread_id: UUID, user_id: UUID, usage_handler: RunUsageHandler
) -> RunnableConfig:
    return {
        "configurable": {"thread_id": str(thread_id)},
        "callbacks": [langfuse_handler, usage_handler],
        "metadata": {"thread_id": str(thread_id), "user_id": str(user_id)},
    }


class AgentEvent(TypedDict):
    type: Literal[
        "thread",
        "message",
        "tool_call",
        "tool_result",
        "tool_request",
        "update",
        "error",
    ]
    data: dict[str, Any]


AgentInput = dict[str, Any] | Command

# Key of the interrupts in an "updates" stream event and in an ainvoke result
INTERRUPT_KEY = "__interrupt__"


class PendingToolCallsError(Exception):
    """The run is paused on client tool calls, so it can't take a new prompt."""

    def __init__(self, pending: list[ClientToolCall]):
        super().__init__("The thread is waiting for the results of client tool calls.")
        self.pending = pending


class NoPendingToolCallsError(Exception):
    """Tool results were sent, but the run isn't paused on any client tool calls."""

    def __init__(self):
        super().__init__("The thread has no pending client tool calls.")


class InvalidToolResultsError(Exception):
    """The tool results don't match the pending client tool calls."""


def _client_tool_calls(interrupts: tuple[Interrupt, ...]) -> list[ClientToolCall]:
    return [i.value for i in interrupts]


async def build_agent_input(
    agent: CompiledStateGraph,
    thread_id: UUID,
    prompt: str | None,
    tool_results: list[ToolResultCreate] | None,
) -> AgentInput:
    """Returns the input that starts a turn with the prompt, or continues the run
    paused on client tool calls with their results.

    Raises PendingToolCallsError for a prompt while the run is paused,
    NoPendingToolCallsError for results while it isn't, and InvalidToolResultsError
    if the results don't match the pending calls exactly.
    """

    state = await agent.aget_state({"configurable": {"thread_id": str(thread_id)}})
    interrupts: tuple[Interrupt, ...] = state.interrupts

    if tool_results is None:
        if interrupts:
            raise PendingToolCallsError(_client_tool_calls(interrupts))
        return {"messages": [{"role": "user", "content": prompt}]}

    if not interrupts:
        raise NoPendingToolCallsError()

    results = {r.tool_call_id: r for r in tool_results}
    if len(results) != len(tool_results):
        raise InvalidToolResultsError("tool_results contains a tool_call_id twice.")
    pending = {i.value["tool_call_id"]: i for i in interrupts}
    if unknown := results.keys() - pending.keys():
        raise InvalidToolResultsError(
            f"Unknown tool_call_id(s): {', '.join(sorted(unknown))}."
        )
    if missing := pending.keys() - results.keys():
        raise InvalidToolResultsError(
            f"Missing results for tool_call_id(s): {', '.join(sorted(missing))}."
        )

    resume: dict[str, ClientToolResult] = {
        pending[call_id].id: {"content": r.content, "is_error": r.is_error}
        for call_id, r in results.items()
    }
    return Command(resume=resume)


def _extract_content(token: Any) -> str:
    if hasattr(token, "text") and token.text:
        return token.text
    content = getattr(token, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        )
    return ""


async def stream_agent(
    session: AsyncSession,
    agent: CompiledStateGraph,
    agent_input: AgentInput,
    thread_id: UUID,
    user_id: UUID,
    model_uuid: UUID,
) -> AsyncGenerator[AgentEvent]:

    usage_handler = RunUsageHandler()
    config = _run_config(
        thread_id=thread_id, user_id=user_id, usage_handler=usage_handler
    )
    run_id: UUID = await insert_message_run_content(
        session=session, thread_id=thread_id, user_id=user_id
    )
    log.debug(f"Streaming agent with Model UUID {model_uuid}.")
    yield {"type": "thread", "data": {"thread_id": str(thread_id)}}
    try:
        async for event in agent.astream(
            agent_input,
            config=config,
            stream_mode=["messages", "updates"],
            version="v2",
        ):
            if event["type"] == "messages":
                token, metadata = event["data"]

                if isinstance(token, AIMessageChunk):
                    if token.tool_call_chunks:
                        for chunk in token.tool_call_chunks:
                            yield {
                                "type": "tool_call",
                                "data": {
                                    "name": chunk.get("name"),
                                    "args": chunk.get("args", ""),
                                    "id": chunk.get("id"),
                                    "index": chunk.get("index", 0),
                                    "metadata": metadata,
                                },
                            }

                    content = _extract_content(token)
                    if content:
                        yield {
                            "type": "message",
                            "data": {"content": content, "metadata": metadata},
                        }

                elif isinstance(token, ToolMessage):
                    yield {
                        "type": "tool_result",
                        "data": {
                            "content": token.content,
                            "name": token.name,
                            "tool_call_id": token.tool_call_id,
                            "metadata": metadata,
                        },
                    }

            elif event["type"] == "updates":
                data = event["data"]
                # The run paused on client tool calls. The stream ends after this event,
                # and the client continues the run by sending the results.
                if isinstance(data, dict) and INTERRUPT_KEY in data:
                    yield {
                        "type": "tool_request",
                        "data": {"tool_calls": _client_tool_calls(data[INTERRUPT_KEY])},
                    }
                else:
                    yield {"type": "update", "data": data}
    finally:
        await _record_run_usage(
            session=session,
            usage=usage_handler.usage,
            run_id=run_id,
            thread_id=thread_id,
            user_id=user_id,
            model_uuid=model_uuid,
        )


async def stream_agent_messages(
    session: AsyncSession,
    agent: CompiledStateGraph,
    agent_input: AgentInput,
    run_id: UUID,
    thread_id: UUID,
    user_id: UUID,
    model_uuid: UUID,
    usage_handler: RunUsageHandler,
) -> AsyncGenerator[tuple[BaseMessage, dict[str, Any]]]:
    """Runs the agent for an already inserted message run, yielding every message (or
    message chunk) with its LangGraph metadata.

    The token usage is recorded when the run ends, also if it fails, and is available
    to the caller in usage_handler.
    """
    config = _run_config(
        thread_id=thread_id, user_id=user_id, usage_handler=usage_handler
    )
    log.debug(f"Streaming agent messages with Model UUID {model_uuid}.")
    try:
        async for event in agent.astream(
            agent_input, config=config, stream_mode=["messages"], version="v2"
        ):
            if event["type"] == "messages":
                yield event["data"]
    finally:
        await _record_run_usage(
            session=session,
            usage=usage_handler.usage,
            run_id=run_id,
            thread_id=thread_id,
            user_id=user_id,
            model_uuid=model_uuid,
        )


class AgentRunResult(TypedDict):
    messages: list[BaseMessage]
    # Client tool calls the run is paused on; empty if the run finished
    pending_tool_calls: list[ClientToolCall]


async def run_agent(
    agent: CompiledStateGraph,
    agent_input: AgentInput,
    thread_id: UUID,
    user_id: UUID,
    session: AsyncSession,
    model_uuid: UUID,
) -> AgentRunResult:
    """Runs the agent to completion (non-streaming) and returns the final messages.

    Records a message run and its token usage. Usage is recorded even when the run
    fails, since the model calls made before the error were still billed. If the run
    pauses on client tool calls, the pending calls are returned so the caller can
    resume the run with their results via build_agent_input.
    """

    run_id: UUID = await insert_message_run_content(
        session=session, thread_id=thread_id, user_id=user_id
    )
    usage_handler = RunUsageHandler()
    config = _run_config(
        thread_id=thread_id, user_id=user_id, usage_handler=usage_handler
    )
    log.debug(f"Running Agent with Model UUID {model_uuid}.")
    try:
        result = await agent.ainvoke(agent_input, config=config)
    finally:
        # Also on errors, the model calls made before the error were still billed.
        await _record_run_usage(
            session=session,
            usage=usage_handler.usage,
            run_id=run_id,
            thread_id=thread_id,
            user_id=user_id,
            model_uuid=model_uuid,
        )
    return {
        "messages": result["messages"],
        "pending_tool_calls": _client_tool_calls(result.get(INTERRUPT_KEY, ())),
    }
