"""Converts Open Responses input items to LangChain messages."""

import json
import mimetypes
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)

from api.v1.inference.responses.models import (
    CompactionItem,
    ContentPart,
    FunctionCallItem,
    FunctionCallOutputItem,
    InputFileContent,
    InputImageContent,
    InputItem,
    ItemReference,
    MessageItem,
    OutputTextContent,
    ReasoningItem,
    RefusalContent,
    ServerToolCallItem,
)

_DATA_URL = re.compile(
    r"^data:(?P<mime>[\w.+-]+/[\w.+-]+);base64,(?P<data>[A-Za-z0-9+/=\s]+)$"
)
_REMOTE_URL = re.compile(r"^https?://", re.IGNORECASE)


class InvalidInputError(ValueError):
    """The input items can't be given to the model."""


@dataclass
class _ModelTurn:
    """Collects the items that together form one model reply and its tool results."""

    texts: list[str] = field(default_factory=list)
    calls: list[ToolCall] = field(default_factory=list)
    results: list[ToolMessage] = field(default_factory=list)
    # Whether an output from the client was added, after which a new call belongs to
    # the next reply. Server tool calls carry their own result, so they don't count.
    has_client_output: bool = False

    def messages(self) -> list[BaseMessage]:
        reply: list[BaseMessage] = []
        if self.texts or self.calls:
            reply.append(
                AIMessage(content="\n\n".join(self.texts), tool_calls=self.calls)
            )
        return [*reply, *self.results]


def _image_block(part: InputImageContent) -> dict[str, Any]:
    url = part.image_url
    # Anything else (e.g. a file path) must not reach the providers' own loaders
    if not url or not (_REMOTE_URL.match(url) or _DATA_URL.match(url)):
        raise InvalidInputError("image_url must be an http(s) URL or a base64 data URL")
    image: dict[str, Any] = {"url": url}
    if part.detail:
        image["detail"] = part.detail
    return {"type": "image_url", "image_url": image}


def _file_block(part: InputFileContent) -> dict[str, Any]:
    filename = part.filename or "file"
    guessed = mimetypes.guess_type(filename)[0] or "application/pdf"
    if part.file_data:
        data_url = _DATA_URL.match(part.file_data)
        return {
            "type": "file",
            "base64": data_url["data"] if data_url else part.file_data,
            "mime_type": data_url["mime"] if data_url else guessed,
            "filename": filename,
        }
    if part.file_url and _REMOTE_URL.match(part.file_url):
        return {"type": "file", "url": part.file_url, "mime_type": guessed}
    raise InvalidInputError("input_file requires file_data or an http(s) file_url")


def _part_text(part: ContentPart) -> str | None:
    """Returns the text of a part, or None if it is an image or file."""
    if isinstance(part, InputImageContent | InputFileContent):
        return None
    return part.refusal if isinstance(part, RefusalContent) else part.text


def _text_only(content: str | list[ContentPart], role: str) -> str:
    if isinstance(content, str):
        return content
    texts = [_part_text(part) for part in content]
    if None in texts:
        raise InvalidInputError(f"A message with role '{role}' can only contain text")
    return "\n".join(t for t in texts if t)


def _content(content: str | list[ContentPart]) -> str | list[str | dict[str, Any]]:
    """Returns content as LangChain content, as a plain str if it is only text."""
    if isinstance(content, str):
        return content
    blocks: list[str | dict[str, Any]] = []
    for part in content:
        if isinstance(part, InputImageContent):
            blocks.append(_image_block(part))
        elif isinstance(part, InputFileContent):
            blocks.append(_file_block(part))
        elif isinstance(part, OutputTextContent | RefusalContent):
            raise InvalidInputError(f"Unexpected content type '{part.type}'")
        else:
            blocks.append({"type": "text", "text": part.text})
    if len(blocks) == 1 and isinstance(blocks[0], dict) and "text" in blocks[0]:
        return blocks[0]["text"]
    return blocks


def _tool_call(item: FunctionCallItem | ServerToolCallItem) -> ToolCall:
    try:
        args = json.loads(item.arguments) if item.arguments.strip() else {}
    except json.JSONDecodeError:
        args = None
    if not isinstance(args, dict):
        raise InvalidInputError(
            f"arguments of call '{item.call_id}' must be a JSON object"
        )
    return ToolCall(name=item.name, args=args, id=item.call_id, type="tool_call")


def _remote_urls(messages: Sequence[BaseMessage]) -> Iterator[str]:
    for message in messages:
        if not isinstance(message.content, list):
            continue
        for block in message.content:
            if not isinstance(block, dict):
                continue
            image = block.get("image_url")
            url = image.get("url") if isinstance(image, dict) else block.get("url")
            if isinstance(url, str) and _REMOTE_URL.match(url):
                yield url


def to_messages(items: str | Sequence[InputItem]) -> list[BaseMessage]:
    """Returns the input as messages.

    Function calls that follow each other become one model reply with several calls,
    as providers expect every call of a reply to be answered right after it.

    Raises InvalidInputError if an item is not supported or not valid.
    """
    if isinstance(items, str):
        return [HumanMessage(content=items)]

    messages: list[BaseMessage] = []
    turn = _ModelTurn()
    for item in items:
        match item:
            case MessageItem(role="assistant"):
                if turn.results:
                    messages += turn.messages()
                    turn = _ModelTurn()
                turn.texts.append(_text_only(item.content, role=item.role))
            case MessageItem():
                messages += turn.messages()
                turn = _ModelTurn()
                messages.append(
                    HumanMessage(content=_content(item.content))
                    if item.role == "user"
                    else SystemMessage(content=_text_only(item.content, item.role))
                )
            case FunctionCallItem() | ServerToolCallItem():
                if turn.has_client_output:
                    messages += turn.messages()
                    turn = _ModelTurn()
                turn.calls.append(_tool_call(item))
                if isinstance(item, ServerToolCallItem):
                    turn.results.append(
                        ToolMessage(
                            content=item.output or "",
                            name=item.name,
                            tool_call_id=item.call_id,
                            status="error" if item.is_error else "success",
                        )
                    )
            case FunctionCallOutputItem():
                turn.has_client_output = True
                turn.results.append(
                    ToolMessage(
                        content=_content(item.output), tool_call_id=item.call_id
                    )
                )
            case ReasoningItem():
                # Providers only accept their own signed reasoning, which isn't exposed
                pass
            case ItemReference():
                raise InvalidInputError(
                    "Item references are not supported, send the full items or use "
                    "previous_response_id"
                )
            case CompactionItem():
                raise InvalidInputError("Compaction items are not supported")
    return messages + turn.messages()


def validate_messages(
    messages: Sequence[BaseMessage], allow_remote_urls: bool = True
) -> None:
    """Checks the full context (history and input) before it is sent to the model, and
    sets the tool name on tool results that lack it.

    Every tool call must be answered before the next message, and every result must
    belong to a call; providers reject anything else. allow_remote_urls must be False
    if the provider's LangChain integration downloads URLs itself: that would let
    clients make this server send requests to internal addresses.

    Raises InvalidInputError if a check fails.
    """
    if not allow_remote_urls and any(_remote_urls(messages)):
        raise InvalidInputError(
            "This provider doesn't support image or file URLs, send the data as base64"
        )

    open_calls: dict[str | None, str] = {}
    for message in messages:
        if isinstance(message, SystemMessage):
            # Moved to the system prompt, so they don't separate a call from its result
            continue
        if isinstance(message, ToolMessage):
            name = open_calls.pop(message.tool_call_id, None)
            if name is None:
                raise InvalidInputError(
                    f"No tool call found for output with call_id '{message.tool_call_id}'"
                )
            message.name = message.name or name
            continue
        if open_calls:
            break
        if isinstance(message, AIMessage):
            open_calls = {call["id"]: call["name"] for call in message.tool_calls}
    if open_calls:
        raise InvalidInputError(
            f"No tool output found for call_id(s): {', '.join(map(str, open_calls))}"
        )
