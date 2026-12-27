"""Builds an Open Responses response, and its stream of events, from agent messages."""

import json
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ToolMessage,
)
from langchain_core.messages.ai import UsageMetadata

from api.v1.inference.responses.models import (
    SERVER_TOOL_CALL_TYPE,
    ErrorDetail,
    IncompleteDetails,
    InputTokensDetails,
    OutputTokensDetails,
    ResponseError,
    ResponseRead,
    ResponseUsage,
)

from .middleware import (
    IncompleteReason,
    get_incomplete_reason,
    is_client_call_placeholder,
)

# Names LangChain gives to the graph nodes whose messages are part of the output.
# Messages of other nodes are changes to existing ones, made by middleware.
_MODEL_NODE = "model"
_TOOLS_NODE = "tools"

Event = dict[str, Any]


@dataclass
class _ToolCall:
    """A tool call that is being streamed."""

    index: int | str | None
    call_id: str | None = None
    name: str = ""
    arguments: str = ""
    # Position in the output, None while the item has not been added
    output_index: int | None = None


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex}"


def _to_usage(usage: UsageMetadata | None) -> ResponseUsage:
    counts = usage or UsageMetadata(input_tokens=0, output_tokens=0, total_tokens=0)
    return ResponseUsage(
        input_tokens=counts["input_tokens"],
        output_tokens=counts["output_tokens"],
        total_tokens=counts["total_tokens"],
        input_tokens_details=InputTokensDetails(
            cached_tokens=(counts.get("input_token_details") or {}).get("cache_read")
            or 0
        ),
        output_tokens_details=OutputTokensDetails(
            reasoning_tokens=(counts.get("output_token_details") or {}).get("reasoning")
            or 0
        ),
    )


def _output_text(text: str) -> dict[str, Any]:
    return {"type": "output_text", "text": text, "annotations": [], "logprobs": []}


def _reasoning_text(message: AIMessage) -> str:
    return "".join(
        block.get("reasoning") or ""
        for block in message.content_blocks
        if block["type"] == "reasoning"
    )


def _tool_output(message: ToolMessage) -> str:
    """Returns a tool result as text. Results that aren't text are returned as JSON."""
    return str(message.text) or (
        json.dumps(message.content, default=str) if message.content else ""
    )


class ResponseStream:
    """Translates the messages of one agent run to Open Responses events.

    Call start(), then add_message() for every message, then finish() or fail(). Each
    returns the events to send. response always holds the current state, so without
    streaming the events can be ignored and response returned at the end.
    """

    def __init__(self, response: ResponseRead, client_tool_names: Iterable[str]):
        self.response = response
        self._client_tool_names = set(client_tool_names)
        self._sequence_number = 0
        # The model call the open items belong to. Message IDs can't be used for this,
        # as some providers change the ID halfway through a reply.
        self._step: Any = None
        self._message_index: int | None = None
        self._reasoning_index: int | None = None
        self._calls: list[_ToolCall] = []
        # Output position of the server tool calls that wait for a result, by call ID
        self._running: dict[str | None, int] = {}
        self._incomplete_reason: IncompleteReason | None = None

    def _event(self, type_: str, **fields: Any) -> Event:
        event = {"type": type_, "sequence_number": self._sequence_number, **fields}
        self._sequence_number += 1
        return event

    def _response_event(self, type_: str) -> Event:
        return self._event(type_, response=self.response.model_dump(mode="json"))

    def _item_event(self, type_: str, index: int, **fields: Any) -> Event:
        """An event about a part of an item."""
        item_id = self.response.output[index]["id"]
        return self._event(type_, item_id=item_id, output_index=index, **fields)

    def _add_item(self, item: dict[str, Any]) -> tuple[int, Event]:
        self.response.output.append(item)
        index = len(self.response.output) - 1
        return index, self._event(
            "response.output_item.added", output_index=index, item=item.copy()
        )

    def _finish_item(self, index: int, status: str = "completed") -> Event:
        item = self.response.output[index]
        item["status"] = status
        return self._event(
            "response.output_item.done", output_index=index, item=item.copy()
        )

    def _add_text(self, delta: str) -> list[Event]:
        events = self._close_reasoning()
        if self._message_index is None:
            self._message_index, added = self._add_item(
                {
                    "id": _new_id("msg"),
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                }
            )
            events += [
                added,
                self._item_event(
                    "response.content_part.added",
                    self._message_index,
                    content_index=0,
                    part=_output_text(""),
                ),
            ]
            self.response.output[self._message_index]["content"] = [_output_text("")]
        self.response.output[self._message_index]["content"][0]["text"] += delta
        events.append(
            self._item_event(
                "response.output_text.delta",
                self._message_index,
                content_index=0,
                delta=delta,
                logprobs=[],
            )
        )
        return events

    def _close_text(self, status: str = "completed") -> list[Event]:
        if self._message_index is None:
            return []
        index, self._message_index = self._message_index, None
        part = self.response.output[index]["content"][0]
        return [
            self._item_event(
                "response.output_text.done",
                index,
                content_index=0,
                text=part["text"],
                logprobs=[],
            ),
            self._item_event(
                "response.content_part.done", index, content_index=0, part=part.copy()
            ),
            self._finish_item(index, status),
        ]

    def _add_reasoning(self, delta: str) -> list[Event]:
        events = self._close_text()
        if self._reasoning_index is None:
            self._reasoning_index, added = self._add_item(
                {
                    "id": _new_id("rs"),
                    "type": "reasoning",
                    "status": "in_progress",
                    "summary": [],
                }
            )
            empty = {"type": "summary_text", "text": ""}
            events += [
                added,
                self._item_event(
                    "response.reasoning_summary_part.added",
                    self._reasoning_index,
                    summary_index=0,
                    part=empty.copy(),
                ),
            ]
            self.response.output[self._reasoning_index]["summary"] = [empty]
        self.response.output[self._reasoning_index]["summary"][0]["text"] += delta
        events.append(
            self._item_event(
                "response.reasoning_summary_text.delta",
                self._reasoning_index,
                summary_index=0,
                delta=delta,
            )
        )
        return events

    def _close_reasoning(self, status: str = "completed") -> list[Event]:
        if self._reasoning_index is None:
            return []
        index, self._reasoning_index = self._reasoning_index, None
        part = self.response.output[index]["summary"][0]
        return [
            self._item_event(
                "response.reasoning_summary_text.done",
                index,
                summary_index=0,
                text=part["text"],
            ),
            self._item_event(
                "response.reasoning_summary_part.done",
                index,
                summary_index=0,
                part=part.copy(),
            ),
            self._finish_item(index, status),
        ]

    def _find_call(self, index: int | str | None, call_id: str | None) -> _ToolCall:
        """Returns the call a chunk belongs to, starting a new one if needed.

        Usually only the first chunk has the ID, and later ones are matched by index.
        Some providers leave out the index, or use the same one for every call.
        """
        for call in reversed(self._calls):
            if index is not None and call.index != index:
                continue
            if call_id and call.call_id and call.call_id != call_id:
                continue
            return call
        self._calls.append(_ToolCall(index=index))
        return self._calls[-1]

    def _add_call_chunk(
        self,
        index: int | str | None,
        call_id: str | None,
        name: str | None,
        arguments: str | None,
    ) -> list[Event]:
        events = self._close_reasoning() + self._close_text()
        call = self._find_call(index=index, call_id=call_id)
        call.call_id = call.call_id or call_id
        call.name = call.name or name or ""
        call.arguments += arguments or ""
        # Server tool calls are added once their arguments are complete
        if call.name not in self._client_tool_names:
            return events
        if call.output_index is None:
            call.call_id = call.call_id or _new_id("call")
            call.output_index, added = self._add_item(
                {
                    "id": _new_id("fc"),
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": call.call_id,
                    "name": call.name,
                    "arguments": "",
                }
            )
            events.append(added)
            # Includes what was received before the name was known
            arguments = call.arguments
        if arguments:
            self.response.output[call.output_index]["arguments"] += arguments
            events.append(
                self._item_event(
                    "response.function_call_arguments.delta",
                    call.output_index,
                    delta=arguments,
                )
            )
        return events

    def _close_client_call(self, call: _ToolCall, status: str) -> list[Event]:
        events: list[Event] = []
        if not call.arguments and status == "completed":
            # Some providers send nothing for a call without arguments
            events += self._add_call_chunk(call.index, call.call_id, None, "{}")
        if call.output_index is not None:
            events += [
                self._item_event(
                    "response.function_call_arguments.done",
                    call.output_index,
                    arguments=self.response.output[call.output_index]["arguments"],
                ),
                self._finish_item(call.output_index, status),
            ]
        return events

    def _close_model_call(self) -> list[Event]:
        """Closes every item of the current model call."""
        cut_off = self._incomplete_reason is not None
        last_status = "incomplete" if cut_off else "completed"
        events = self._close_reasoning(last_status) + self._close_text(last_status)
        calls = self._calls
        client_calls = [c for c in calls if c.name in self._client_tool_names]
        for call in client_calls:
            # Only the last item can be the one that was cut off
            is_last = call is calls[-1]
            events += self._close_client_call(
                call, last_status if is_last else "completed"
            )
        self._calls = []
        if cut_off:
            # The run ends, so the server tools are not run
            return events
        for call in calls:
            if call in client_calls:
                continue
            index, added = self._add_item(
                {
                    "id": _new_id("tc"),
                    "type": SERVER_TOOL_CALL_TYPE,
                    "status": "in_progress",
                    "call_id": call.call_id,
                    "name": call.name,
                    "arguments": call.arguments or "{}",
                    "output": None,
                    "is_error": False,
                }
            )
            self._running[call.call_id] = index
            events.append(added)
        return events

    def _add_tool_result(self, message: ToolMessage) -> list[Event]:
        events = self._close_model_call()
        index = self._running.pop(message.tool_call_id, None)
        if index is None or is_client_call_placeholder(message):
            return events
        self.response.output[index].update(
            output=_tool_output(message), is_error=message.status == "error"
        )
        return [*events, self._finish_item(index)]

    def start(self) -> list[Event]:
        return [
            self._response_event("response.created"),
            self._response_event("response.in_progress"),
        ]

    def add_message(
        self, message: BaseMessage, metadata: dict[str, Any]
    ) -> list[Event]:
        """Adds a message, or a chunk of one, from the agent's 'messages' stream."""
        node = metadata.get("langgraph_node")
        if isinstance(message, ToolMessage) and node == _TOOLS_NODE:
            return self._add_tool_result(message)
        if not isinstance(message, AIMessage) or node != _MODEL_NODE:
            return []

        events: list[Event] = []
        if metadata.get("langgraph_step") != self._step:
            events += self._close_model_call()
            self._step = metadata.get("langgraph_step")
        if reasoning := _reasoning_text(message):
            events += self._add_reasoning(reasoning)
        if text := str(message.text):
            events += self._add_text(text)
        is_chunk = isinstance(message, AIMessageChunk)
        if isinstance(message, AIMessageChunk):
            for chunk in message.tool_call_chunks:
                events += self._add_call_chunk(
                    index=chunk.get("index"),
                    call_id=chunk.get("id"),
                    name=chunk.get("name"),
                    arguments=chunk.get("args"),
                )
        else:
            for position, call in enumerate(message.tool_calls):
                events += self._add_call_chunk(
                    index=position,
                    call_id=call["id"],
                    name=call["name"],
                    arguments=json.dumps(call["args"]),
                )
        self._incomplete_reason = (
            get_incomplete_reason(message.response_metadata) or self._incomplete_reason
        )
        if not is_chunk or getattr(message, "chunk_position", None) == "last":
            events += self._close_model_call()
        return events

    def finish(self, usage: UsageMetadata | None) -> list[Event]:
        """Ends the response after the run ended without an error."""
        events = self._close_model_call()
        self.response.usage = _to_usage(usage)
        if self._incomplete_reason:
            self.response.status = "incomplete"
            self.response.incomplete_details = IncompleteDetails(
                reason=self._incomplete_reason
            )
            return [*events, self._response_event("response.incomplete")]
        self.response.status = "completed"
        self.response.completed_at = int(time.time())
        return [*events, self._response_event("response.completed")]

    def fail(self, error: ErrorDetail, usage: UsageMetadata | None) -> list[Event]:
        """Ends the response after the run failed."""
        for item in self.response.output:
            if item["status"] == "in_progress":
                item["status"] = "incomplete"
        self.response.usage = _to_usage(usage)
        self.response.status = "failed"
        self.response.error = ResponseError(
            code=error.code or error.type, message=error.message
        )
        return [
            self._event("error", error=error.model_dump(mode="json")),
            self._response_event("response.failed"),
        ]
