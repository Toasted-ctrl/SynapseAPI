from dataclasses import dataclass
from typing import Any
from uuid import UUID

from fastapi import status
from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool
from sqlalchemy.ext.asyncio import AsyncSession

from api.v1.inference.helpers import (
    ConversationSettings,
    ensure_mcp_access,
    open_checkpointer,
)
from api.v1.inference.models import ClientToolCreate
from api.v1.playground.models import AgentModel, AgentModelParameters, AgentTools
from database.agent import AgentNotFoundError, get_agent_configuration
from database.message_run_content import (
    MessageRunNotFoundError,
    select_message_run_thread_id_by_run_id,
)
from database.provider_configurations import ProviderKeyRegistry
from providers.dataclasses import LangChainCon

from .errors import OpenResponsesError
from .models import (
    AllowedTools,
    FunctionTool,
    FunctionToolChoice,
    JsonSchemaFormat,
    McpTool,
    ReasoningConfig,
    ResponseCreate,
    ServerTool,
)

AGENT_MODEL_PREFIX = "agent/"
RESPONSE_ID_PREFIX = "resp_"


@dataclass(frozen=True)
class ToolSelection:
    """The tools the model gets, after applying tool_choice."""

    server_tools: list[BaseTool]
    client_tools: list[ClientToolCreate]
    # 'any' or a tool name if the model must call a tool
    forced: str | None = None


@dataclass(frozen=True)
class ModelSettings:
    """Extra arguments for the model call."""

    model: dict[str, Any]
    # Only valid together with tools
    tools: dict[str, Any]
    # What is applied of the request, to report in the response
    parallel_tool_calls: bool
    reasoning: ReasoningConfig | None


def _split_model(model: str, registry: ProviderKeyRegistry) -> tuple[str, str]:
    """Splits '<provider>/<model>'. Both can contain slashes, so the longest matching
    Provider name wins."""
    matches = [name for name in registry.names if model.startswith(f"{name}/")]
    provider = max(matches, key=len, default=None)
    if provider is None or len(model) == len(provider) + 1:
        raise OpenResponsesError(
            f"Model '{model}' not found, use '<provider>/<model>' or 'agent/<agent-id>'",
            status_code=status.HTTP_404_NOT_FOUND,
            code="model_not_found",
            param="model",
        )
    return provider, model[len(provider) + 1 :]


def _to_client_tool(tool: FunctionTool) -> ClientToolCreate:
    schema = {"type": "object", "properties": {}, **(tool.parameters or {})}
    if schema["type"] != "object":
        raise OpenResponsesError(
            f"parameters of tool '{tool.name}' must be a JSON Schema with type 'object'",
            param="tools",
        )
    return ClientToolCreate(
        name=tool.name, description=tool.description or tool.name, input_schema=schema
    )


def _to_agent_tools(tools: list[ServerTool]) -> AgentTools:
    types = {t.type for t in tools}
    return AgentTools(
        # Without duplicates, which would give the model every tool twice
        mcp_ids=list(dict.fromkeys(t.id for t in tools if isinstance(t, McpTool))),
        web_search="synapse:web_search" in types,
        user_vs_files="synapse:file_search" in types,
        user_vs_memories="synapse:memory_search" in types,
        user_vs_skills="synapse:skill_search" in types,
    )


def to_response_id(run_id: UUID) -> str:
    return f"{RESPONSE_ID_PREFIX}{run_id.hex}"


def reject_unsupported(payload: ResponseCreate) -> None:
    """Raises an error for settings that would change the result, but can't be applied."""
    unsupported = {
        "background": payload.background,
        "max_tool_calls": payload.max_tool_calls,
        "top_logprobs": payload.top_logprobs,
        "include": "message.output_text.logprobs" in (payload.include or []),
    }
    for param, is_set in unsupported.items():
        if is_set:
            raise OpenResponsesError(
                f"{param} is not supported", code="unsupported_parameter", param=param
            )


async def resolve_response_settings(
    payload: ResponseCreate,
    registry: ProviderKeyRegistry,
    session: AsyncSession,
    user_id: UUID,
) -> ConversationSettings:
    """Returns the settings of the Agent or model that the request refers to."""
    overrides = {
        name: value
        for name in ("temperature", "top_p", "top_k", "max_output_tokens")
        if (value := getattr(payload, name)) is not None
    }
    server_tools = [t for t in payload.tools or [] if not isinstance(t, FunctionTool)]
    if not payload.model.startswith(AGENT_MODEL_PREFIX):
        provider, name = _split_model(model=payload.model, registry=registry)
        tools = _to_agent_tools(server_tools)
        await ensure_mcp_access(user_id=user_id, mcp_ids=tools.mcp_ids, session=session)
        return ConversationSettings(
            model=AgentModel(
                provider=provider,
                name=name,
                parameters=AgentModelParameters(**overrides),
            ),
            system_prompt=payload.instructions,
            tools=tools,
        )

    if server_tools:
        raise OpenResponsesError(
            f"Tool '{server_tools[0].type}' can't be combined with an Agent, which has "
            "its own tools",
            param="tools",
        )

    try:
        agent = await get_agent_configuration(
            session=session,
            user_id=user_id,
            agent_id=UUID(payload.model.removeprefix(AGENT_MODEL_PREFIX)),
        )
    except (ValueError, AgentNotFoundError) as e:
        raise OpenResponsesError(
            f"Model '{payload.model}' not found",
            status_code=status.HTTP_404_NOT_FOUND,
            code="model_not_found",
            param="model",
        ) from e
    prompts = [p for p in (agent.system_prompt, payload.instructions) if p]
    return ConversationSettings(
        model=agent.model.model_copy(
            update={"parameters": agent.model.parameters.model_copy(update=overrides)}
        ),
        system_prompt="\n\n".join(prompts) or None,
        tools=agent.tools,
    )


def select_tools(
    payload: ResponseCreate, server_tools: list[BaseTool]
) -> ToolSelection:
    """Applies tool_choice. Tools the model must not call are left out altogether, so
    it is a hard constraint, also if the model ignores it."""
    client_tools = [
        _to_client_tool(t) for t in payload.tools or [] if isinstance(t, FunctionTool)
    ]
    names = [t.name for t in client_tools] + [t.name for t in server_tools]
    if duplicates := {n for n in names if names.count(n) > 1}:
        raise OpenResponsesError(
            f"Tool name(s) used more than once: {', '.join(sorted(duplicates))}",
            param="tools",
        )

    choice = payload.tool_choice
    mode = choice.mode if isinstance(choice, AllowedTools) else choice
    if mode == "none":
        return ToolSelection(server_tools=[], client_tools=[])
    if isinstance(choice, AllowedTools):
        allowed = {t.name for t in choice.tools}
    elif isinstance(choice, FunctionToolChoice):
        allowed = {choice.name}
    else:
        allowed = set(names)
    if unknown := allowed - set(names):
        raise OpenResponsesError(
            f"tool_choice contains unknown tool(s): {', '.join(sorted(unknown))}",
            param="tool_choice",
        )
    if isinstance(choice, FunctionToolChoice):
        # The other tools stay available for the model calls after the forced one
        return ToolSelection(server_tools, client_tools, forced=choice.name)
    if mode == "required" and not allowed:
        raise OpenResponsesError(
            "tool_choice 'required' needs at least one tool", param="tool_choice"
        )
    return ToolSelection(
        server_tools=[t for t in server_tools if t.name in allowed],
        client_tools=[t for t in client_tools if t.name in allowed],
        forced="any" if mode == "required" else None,
    )


def build_model_settings(
    payload: ResponseCreate, langchain_con: LangChainCon, use_responses_api: bool
) -> ModelSettings:
    """Returns the settings that build_llm has no argument for, as far as the
    Provider's LangChain integration supports them."""
    is_openai = langchain_con == LangChainCon.OPENAI
    model: dict[str, Any] = {}
    for name in ("presence_penalty", "frequency_penalty"):
        if value := getattr(payload, name):
            if not is_openai:
                raise OpenResponsesError(
                    f"{name} is not supported by this model",
                    code="unsupported_parameter",
                    param=name,
                )
            model[name] = value

    if payload.text and isinstance(payload.text.format, JsonSchemaFormat):
        # All integrations accept OpenAI's format and convert it to their own
        text_format = payload.text.format
        json_schema: dict[str, Any] = {
            "name": text_format.name,
            "schema": text_format.json_schema,
        }
        if is_openai:
            # ChatOpenAI takes the name from the title if there are tools as well
            json_schema["schema"] = {
                **text_format.json_schema,
                "title": text_format.name,
            }
        if text_format.description:
            json_schema["description"] = text_format.description
        if text_format.strict is not None:
            json_schema["strict"] = text_format.strict
        model["response_format"] = {"type": "json_schema", "json_schema": json_schema}
    if is_openai and payload.text and payload.text.verbosity:
        model["verbosity"] = payload.text.verbosity

    reasoning = None
    if is_openai and payload.reasoning and payload.reasoning.effort:
        if use_responses_api:
            reasoning = payload.reasoning
            model["reasoning"] = reasoning.model_dump(exclude_none=True)
        else:
            # Chat Completions has no reasoning summaries
            reasoning = ReasoningConfig(effort=payload.reasoning.effort)
            model["reasoning_effort"] = reasoning.effort

    sequential = payload.parallel_tool_calls is False and langchain_con in (
        LangChainCon.OPENAI,
        LangChainCon.ANTHROPIC,
    )
    return ModelSettings(
        model=model,
        tools={"parallel_tool_calls": False} if sequential else {},
        parallel_tool_calls=not sequential,
        reasoning=reasoning,
    )


async def select_previous_messages(
    session: AsyncSession, user_id: UUID, previous_response_id: str
) -> list[BaseMessage]:
    """Returns the input and output messages of an earlier response, including those of
    the responses before it."""
    not_found = OpenResponsesError(
        f"Previous response with id '{previous_response_id}' not found",
        code="previous_response_not_found",
        param="previous_response_id",
    )
    try:
        thread_id = await select_message_run_thread_id_by_run_id(
            session=session,
            run_id=UUID(previous_response_id.removeprefix(RESPONSE_ID_PREFIX)),
            user_id=user_id,
        )
    except (ValueError, MessageRunNotFoundError) as e:
        raise not_found from e

    async with open_checkpointer() as checkpointer:
        checkpoint = await checkpointer.aget_tuple(
            {"configurable": {"thread_id": str(thread_id)}}
        )
    # Nothing is stored for a response created with store=false
    if checkpoint is None:
        raise not_found
    messages = checkpoint.checkpoint["channel_values"].get("messages")
    if not messages:
        raise not_found
    return messages
