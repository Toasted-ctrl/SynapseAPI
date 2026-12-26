"""Agent behaviour that Open Responses requires, added to the agent as middleware."""

from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
    hook_config,
)
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.runtime import Runtime
from langgraph.types import Command

from api.v1.inference.models import ClientToolCreate
from tools.client_tools import build_client_tool

IncompleteReason = Literal["max_output_tokens", "content_filter"]

# Marks the placeholder result of a client tool call, see OpenResponsesMiddleware
_CLIENT_CALL_MARKER = "synapse_client_call"

# How providers report that a reply was cut off, in lower case
_INCOMPLETE_REASONS: dict[str, IncompleteReason] = {
    "length": "max_output_tokens",
    "max_tokens": "max_output_tokens",
    "max_output_tokens": "max_output_tokens",
    "content_filter": "content_filter",
    "refusal": "content_filter",
    "safety": "content_filter",
    "prohibited_content": "content_filter",
    "blocklist": "content_filter",
    "spii": "content_filter",
}
_TOOL_CALL_BLOCKS = {"tool_use", "tool_call", "function_call", "input_json_delta"}


def is_client_call_placeholder(message: BaseMessage) -> bool:
    return bool(message.additional_kwargs.get(_CLIENT_CALL_MARKER))


def get_incomplete_reason(metadata: dict[str, Any]) -> IncompleteReason | None:
    """Returns why a reply was cut off, from its response metadata, or None if it was
    not (or not yet known, for a chunk)."""
    details = metadata.get("incomplete_details")
    reasons = (
        details.get("reason") if isinstance(details, dict) else None,
        metadata.get("finish_reason"),
        metadata.get("stop_reason"),
        metadata.get("done_reason"),
    )
    for reason in reasons:
        if isinstance(reason, str) and reason.lower() in _INCOMPLETE_REASONS:
            return _INCOMPLETE_REASONS[reason.lower()]
    return None


def _without_tool_calls(message: AIMessage) -> AIMessage:
    content = message.content
    if isinstance(content, list):
        content = [
            block
            for block in content
            if not (isinstance(block, dict) and block.get("type") in _TOOL_CALL_BLOCKS)
        ]
    return message.model_copy(
        update={
            "content": content,
            "tool_calls": [],
            "invalid_tool_calls": [],
            "additional_kwargs": {
                k: v for k, v in message.additional_kwargs.items() if k != "tool_calls"
            },
        }
    )


class OpenResponsesMiddleware(AgentMiddleware):
    """Applies the settings of one request. Must not be shared between requests.

    A call of a client tool ends the run, unlike ClientToolsMiddleware, which pauses
    it. The client continues with a new response, whose input holds the results. The
    tools node gives every call a result, so client calls get a placeholder that is
    removed before the next model call, once the server tools of the same reply ran.
    """

    def __init__(
        self,
        client_tools: Sequence[ClientToolCreate] = (),
        tool_choice: str | None = None,
        model_settings: dict[str, Any] | None = None,
        tool_settings: dict[str, Any] | None = None,
    ):
        """
        Args:
            client_tools: Tools the client runs itself.
            tool_choice: 'any' or a tool name, to force a tool call.
            model_settings: Extra arguments for every model call.
            tool_settings: Extra arguments for model calls that have tools.
        """
        super().__init__()
        self.tools: list[BaseTool] = [build_client_tool(s) for s in client_tools]
        self._client_tool_names = {t.name for t in self.tools}
        self._tool_choice = tool_choice
        self._model_settings = model_settings or {}
        self._tool_settings = tool_settings or {}

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        settings = {**request.model_settings, **self._model_settings}
        tool_choice = None
        if request.tools:
            settings |= self._tool_settings
            # Only forced once, or an agent with server tools would never stop
            tool_choice, self._tool_choice = self._tool_choice, None

        # Most providers only accept system messages at the start
        system = [m.text for m in request.messages if isinstance(m, SystemMessage)]
        if request.system_message:
            system.insert(0, request.system_message.text)
        return await handler(
            request.override(
                messages=[
                    m for m in request.messages if not isinstance(m, SystemMessage)
                ],
                system_message=(
                    SystemMessage(content="\n\n".join(system)) if system else None
                ),
                tool_choice=tool_choice,
                model_settings=settings,
            )
        )

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        if request.tool_call["name"] not in self._client_tool_names:
            return await handler(request)
        return ToolMessage(
            content="",
            name=request.tool_call["name"],
            tool_call_id=request.tool_call["id"],
            additional_kwargs={_CLIENT_CALL_MARKER: True},
        )

    @hook_config(can_jump_to=["end"])
    async def abefore_model(
        self, state: AgentState[Any], runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        """Ends the run if the last reply called client tools."""
        placeholders = [m for m in state["messages"] if is_client_call_placeholder(m)]
        if not placeholders:
            return None
        return {
            "messages": [RemoveMessage(id=str(m.id)) for m in placeholders],
            "jump_to": "end",
        }

    @hook_config(can_jump_to=["end"])
    async def aafter_model(
        self, state: AgentState[Any], runtime: Runtime[Any]
    ) -> dict[str, Any] | None:
        """Ends the run if the reply was cut off, as its tool calls may be too."""
        reply = state["messages"][-1]
        if not isinstance(reply, AIMessage) or not get_incomplete_reason(
            reply.response_metadata
        ):
            return None
        return {"messages": [_without_tool_calls(reply)], "jump_to": "end"}
