"""Request and response bodies of the Open Responses standard, version 2026-04-24.

See https://www.openresponses.org/reference. Fields the API can't honour are still
declared, so v1_responses can reject them instead of silently ignoring them.
"""

from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, Discriminator, Field, Tag

# Item type of tools the API runs itself. Not part of the standard, which requires such
# types to be prefixed with the name of the implementor.
SERVER_TOOL_CALL_TYPE = "synapse:tool_call"

ToolName = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
CallId = Annotated[str, Field(min_length=1)]


# Input content
class InputTextContent(BaseModel):
    type: Literal["input_text"]
    text: str


class OutputTextContent(BaseModel):
    type: Literal["output_text"]
    text: str


class RefusalContent(BaseModel):
    type: Literal["refusal"]
    refusal: str


class InputImageContent(BaseModel):
    type: Literal["input_image"]
    image_url: Annotated[
        str | None, Field(description="An https URL, or a base64 data URL.")
    ] = None
    detail: Literal["low", "high", "auto"] | None = None


class InputFileContent(BaseModel):
    type: Literal["input_file"]
    filename: str | None = None
    file_data: Annotated[
        str | None, Field(description="Base64 content, or a base64 data URL.")
    ] = None
    file_url: str | None = None


ContentPart = Annotated[
    InputTextContent
    | OutputTextContent
    | RefusalContent
    | InputImageContent
    | InputFileContent,
    Field(discriminator="type"),
]


# Input items
class MessageItem(BaseModel):
    type: Literal["message"] = "message"
    role: Literal["user", "assistant", "system", "developer"]
    content: str | list[ContentPart]


class FunctionCallItem(BaseModel):
    type: Literal["function_call"]
    call_id: CallId
    name: ToolName
    arguments: str


class FunctionCallOutputItem(BaseModel):
    type: Literal["function_call_output"]
    call_id: CallId
    output: str | list[ContentPart]


class ReasoningItem(BaseModel):
    """Accepted so clients can send back the whole output, but not given to the model."""

    type: Literal["reasoning"]


class ServerToolCallItem(BaseModel):
    """A tool the API ran itself, as returned in an earlier response's output."""

    type: Literal["synapse:tool_call"]
    call_id: CallId
    name: str
    arguments: str
    output: str | None = None
    is_error: bool = False


class ItemReference(BaseModel):
    type: Literal["item_reference"] | None = None
    id: str


class CompactionItem(BaseModel):
    type: Literal["compaction"]
    encrypted_content: str


def _item_type(item: Any) -> str | None:
    """Returns the type of an input item. The standard leaves out the type of an item
    reference, and many clients leave out the one of a message."""
    get = item.get if isinstance(item, dict) else lambda k: getattr(item, k, None)
    return get("type") or ("message" if get("role") else "item_reference")


InputItem = Annotated[
    Annotated[MessageItem, Tag("message")]
    | Annotated[FunctionCallItem, Tag("function_call")]
    | Annotated[FunctionCallOutputItem, Tag("function_call_output")]
    | Annotated[ReasoningItem, Tag("reasoning")]
    | Annotated[ServerToolCallItem, Tag("synapse:tool_call")]
    | Annotated[ItemReference, Tag("item_reference")]
    | Annotated[CompactionItem, Tag("compaction")],
    Discriminator(_item_type),
]


# Tools
class FunctionTool(BaseModel):
    """A tool the client runs itself."""

    type: Literal["function"]
    name: ToolName
    description: str | None = None
    parameters: Annotated[
        dict[str, Any] | None, Field(description="JSON Schema of the arguments.")
    ] = None
    strict: bool | None = None


class McpTool(BaseModel):
    """All tools of an MCP server the user has access to."""

    type: Literal["synapse:mcp"]
    id: Annotated[UUID, Field(description="ID of the MCP server.")]


class BuiltInTool(BaseModel):
    """A tool that is part of the API."""

    type: Literal[
        "synapse:web_search",
        "synapse:file_search",
        "synapse:memory_search",
        "synapse:skill_search",
    ]


# Tools the API runs itself. Like the items of their calls, they aren't part of the
# standard, so their types have the name of the implementor as prefix.
ServerTool = McpTool | BuiltInTool
Tool = Annotated[FunctionTool | ServerTool, Field(discriminator="type")]


class FunctionToolChoice(BaseModel):
    type: Literal["function"]
    name: str


ToolChoiceMode = Literal["none", "auto", "required"]


class AllowedTools(BaseModel):
    type: Literal["allowed_tools"]
    tools: Annotated[list[FunctionToolChoice], Field(min_length=1)]
    mode: ToolChoiceMode = "auto"


ToolChoice = (
    ToolChoiceMode
    | Annotated[FunctionToolChoice | AllowedTools, Field(discriminator="type")]
)


# Output format and reasoning
class TextFormat(BaseModel):
    type: Literal["text"] = "text"


class JsonSchemaFormat(BaseModel):
    type: Literal["json_schema"]
    name: Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")] = "response"
    description: str | None = None
    json_schema: Annotated[dict[str, Any], Field(alias="schema")]
    strict: bool | None = None


class TextConfig(BaseModel):
    format: Annotated[
        TextFormat | JsonSchemaFormat | None, Field(discriminator="type")
    ] = None
    verbosity: Literal["low", "medium", "high"] | None = None


class ReasoningConfig(BaseModel):
    effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = None
    summary: Literal["concise", "detailed", "auto"] | None = None


class ResponseCreate(BaseModel):
    """Request body for creating a response, as defined by Open Responses."""

    model: Annotated[
        str,
        Field(
            min_length=1,
            description=(
                "'<provider>/<model>', e.g. 'Anthropic/<model-name>', or "
                "'agent/<agent-id>' for a stored conversational Agent."
            ),
        ),
    ]
    input: Annotated[
        str | Annotated[list[InputItem], Field(min_length=1)],
        Field(description="A user message, or a list of items."),
    ]
    previous_response_id: Annotated[
        str | None,
        Field(description="Continues from a stored response, which is left as it is."),
    ] = None
    instructions: Annotated[
        str | None,
        Field(
            description=(
                "System prompt for this response only. Added after the Agent's own "
                "system prompt if model is an Agent."
            )
        ),
    ] = None
    tools: Annotated[
        list[Tool] | None,
        Field(
            description=(
                "Tools of type function are run by the client, those with a "
                "'synapse:' type by the API. The latter can't be combined with an "
                "Agent, which has its own."
            )
        ),
    ] = None
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    max_tool_calls: Annotated[int | None, Field(ge=1, description="Not supported.")] = (
        None
    )
    stream: bool | None = None
    store: Annotated[
        bool | None,
        Field(
            description=(
                "Whether the messages are stored, so previous_response_id can refer "
                "to this response. Defaults to true."
            )
        ),
    ] = None
    temperature: Annotated[float | None, Field(ge=0.0, le=2.0)] = None
    top_p: Annotated[float | None, Field(gt=0.0, le=1.0)] = None
    top_k: Annotated[
        int | None,
        Field(ge=1, description="Not part of the standard. Not returned."),
    ] = None
    presence_penalty: Annotated[float | None, Field(ge=-2.0, le=2.0)] = None
    frequency_penalty: Annotated[float | None, Field(ge=-2.0, le=2.0)] = None
    max_output_tokens: Annotated[int | None, Field(ge=16)] = None
    text: TextConfig | None = None
    reasoning: ReasoningConfig | None = None
    truncation: Literal["auto", "disabled"] | None = None
    metadata: Annotated[
        dict[str, Annotated[str, Field(max_length=512)]] | None,
        Field(max_length=16, description="Returned as is."),
    ] = None
    include: list[str] | None = None
    top_logprobs: Annotated[
        int | None, Field(ge=0, le=20, description="Not supported.")
    ] = None
    background: Annotated[bool | None, Field(description="Not supported.")] = None
    service_tier: Literal["auto", "default", "flex", "priority"] | None = None
    safety_identifier: Annotated[str | None, Field(max_length=64)] = None
    prompt_cache_key: Annotated[str | None, Field(max_length=64)] = None


# Response
class InputTokensDetails(BaseModel):
    cached_tokens: int


class OutputTokensDetails(BaseModel):
    reasoning_tokens: int


class ResponseUsage(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int
    input_tokens_details: InputTokensDetails
    output_tokens_details: OutputTokensDetails


class IncompleteDetails(BaseModel):
    reason: Literal["max_output_tokens", "content_filter"]


class ResponseError(BaseModel):
    code: str
    message: str


class ResponseRead(BaseModel):
    """A response as defined by Open Responses. Settings are reported as they were
    applied, which can differ from the request if the provider doesn't support them."""

    id: str
    object: Literal["response"] = "response"
    created_at: Annotated[int, Field(description="Unix time in seconds.")]
    completed_at: int | None = None
    status: Literal["in_progress", "completed", "incomplete", "failed"] = "in_progress"
    incomplete_details: IncompleteDetails | None = None
    model: str
    previous_response_id: str | None = None
    instructions: str | None = None
    output: Annotated[
        list[dict[str, Any]],
        Field(
            description=(
                "Items of type message, reasoning, function_call (a tool the client "
                "must run) and synapse:tool_call (a tool the API ran)."
            )
        ),
    ] = Field(default_factory=list)
    error: ResponseError | None = None
    tools: list[Tool] = Field(default_factory=list)
    tool_choice: ToolChoice = "auto"
    truncation: Literal["auto", "disabled"] = "disabled"
    parallel_tool_calls: bool = True
    text: dict[str, Any] = Field(default_factory=lambda: {"format": {"type": "text"}})
    top_p: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    top_logprobs: int = 0
    temperature: float = 1.0
    reasoning: ReasoningConfig | None = None
    usage: ResponseUsage | None = None
    max_output_tokens: int | None = None
    max_tool_calls: int | None = None
    store: bool = True
    background: bool = False
    service_tier: str = "default"
    metadata: dict[str, str] = Field(default_factory=dict)
    safety_identifier: str | None = None
    prompt_cache_key: str | None = None


class ErrorDetail(BaseModel):
    type: Annotated[str, Field(description="Category, e.g. 'invalid_request'.")]
    code: str | None = None
    message: str
    param: Annotated[
        str | None, Field(description="The request field the error is about.")
    ] = None


class ErrorRead(BaseModel):
    """An error as defined by Open Responses."""

    error: ErrorDetail
