"""Tests of POST /responses, through the real app stack: routing, validation, a real
agent graph and a fake streaming model. Only the database and Provider are replaced.

Everything the endpoint returns is validated against the official JSON schema, from
https://www.openresponses.org/openapi/openapi.json (Apache License 2.0).
"""

import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from jsonschema import Draft202012Validator
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from openai import AsyncOpenAI

from api.v1.inference.responses import helpers
from api.v1.inference.responses import v1_responses as endpoint
from api.v1.playground.models import AgentConfigurationRead
from auth import client as auth_client
from auth.user import authenticate_bearer_user
from database.agent import AgentNotFoundError
from database.message_run_content import MessageRunNotFoundError
from database.provider_configurations import (
    ProviderKeyConfiguration,
    ProviderKeyRegistry,
)
from database.session import get_db_session
from inference import agent as agent_module
from providers.dataclasses import LangChainCon

pytestmark = pytest.mark.asyncio

SCHEMA = json.loads(
    (Path(__file__).parent / "fixtures/openresponses_2026-04-24.json").read_text()
)
EVENT_SCHEMAS = {
    schema["properties"]["type"]["enum"][0]: name
    for name, schema in SCHEMA["components"]["schemas"].items()
    if name.endswith("StreamingEvent")
}
USER = SimpleNamespace(user_id=uuid.uuid4())
AGENT_ID = uuid.uuid4()
MODEL = "Fake/vendor/model-1"
WEATHER = {
    "type": "function",
    "name": "get_weather",
    "description": "Gets the weather.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}
USAGE = {
    "input_tokens": 10,
    "output_tokens": 5,
    "total_tokens": 15,
    "input_token_details": {"cache_read": 4},
    "output_token_details": {"reasoning": 2},
}


class FakeModel(BaseChatModel):
    """Streams scripted chunks, one list per model call, and records its input."""

    script: list[Any]
    calls: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[t.name for t in tools], **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage("unused"))])

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append((messages, kwargs))
        for chunk in self.script.pop(0):
            if isinstance(chunk, Exception):
                raise chunk
            yield ChatGenerationChunk(message=chunk)


def text(*parts: str, **metadata) -> list[AIMessageChunk]:
    return [
        *(AIMessageChunk(content=p) for p in parts),
        AIMessageChunk(content="", usage_metadata=USAGE, response_metadata=metadata),
    ]


def call(name: str, call_id: str, *args: str, index: int = 0) -> list[AIMessageChunk]:
    """The chunks of a tool call. Like most providers, only the first has the ID."""
    first = {"name": name, "id": call_id, "args": "", "index": index}
    rest = [{"name": None, "id": None, "args": a, "index": index} for a in args]
    return [
        AIMessageChunk(content="", tool_call_chunks=[{**c, "type": "tool_call_chunk"}])
        for c in [first, *rest]
    ]


def validate(data: Any, schema_name: str) -> None:
    """Validates against a schema of the standard. The schema doesn't include the item
    types that implementors add, so those are checked separately and left out."""

    def standard_items(items):
        for item in items:
            if ":" in item["type"]:
                assert item["type"].startswith("synapse:")
                assert {"id", "status"} <= item.keys()
        return [i for i in items if ":" not in i["type"]]

    data = json.loads(json.dumps(data))
    response = data if schema_name == "ResponseResource" else data.get("response")
    if response:
        response["output"] = standard_items(response["output"])
        response["tools"] = [t for t in response["tools"] if ":" not in t["type"]]
    if "item" in data and not standard_items([data["item"]]):
        return
    Draft202012Validator(
        {"$ref": f"#/components/schemas/{schema_name}", **SCHEMA}
    ).validate(data)


def parse_sse(body: str) -> list[dict[str, Any]]:
    """Returns the events, checked against the rules that apply to every stream."""
    events = []
    for block in body.strip().split("\n\n"):
        event_line, data_line = block.split("\n")
        event = json.loads(data_line.removeprefix("data: "))
        assert event_line == f"event: {event['type']}"
        validate(event, EVENT_SCHEMAS[event["type"]])
        events.append(event)

    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    assert [e["type"] for e in events[:2]] == [
        "response.created",
        "response.in_progress",
    ]
    terminal = {"response.completed", "response.incomplete", "response.failed"}
    assert [e["type"] in terminal for e in events].count(True) == 1
    assert events[-1]["type"] in terminal

    # An item is added before, and done after, all of its other events
    state: dict[int, str] = {}
    for e in events:
        if "output_index" not in e:
            continue
        index = e["output_index"]
        if e["type"] == "response.output_item.added":
            assert index == len(state)
            state[index] = "open"
        else:
            assert state[index] == "open"
        if e["type"] == "response.output_item.done":
            state[index] = "done"
            assert events[-1]["response"]["output"][index] == e["item"]
    if events[-1]["type"] != "response.failed":
        assert set(state.values()) <= {"done"}
    return events


class Env:
    """The app with everything outside of it replaced."""

    def __init__(self, monkeypatch):
        self.checkpointer = InMemorySaver()
        self.runs: dict[uuid.UUID, uuid.UUID] = {}
        self.server_calls: list[str] = []
        self.tool_kwargs: dict[str, Any] = {}
        self.mcp_id = uuid.uuid4()
        self.session = AsyncMock()
        self.con = LangChainCon.OPENAI
        self.use_responses_api = False
        self.model: FakeModel | None = None
        self.build_llm_kwargs: dict[str, Any] = {}
        self.insert_usage = AsyncMock()
        self.agent_config = AgentConfigurationRead(
            id=AGENT_ID,
            name="Agent",
            system_prompt="You are an agent.",
            model={
                "provider": "Fake",
                "name": "vendor/model-1",
                "parameters": {"temperature": 0.3},
            },
            tools={"web_search": True},
        )

        @tool
        def web_search(query: str) -> str:
            """Searches the web."""
            self.server_calls.append(query)
            if query == "fail":
                raise RuntimeError("search is down")
            return f"results for {query}"

        async def get_tools(web_search: bool, **kwargs):
            self.tool_kwargs = {"web_search": web_search, **kwargs}
            return [self._web_search] if web_search else []

        self._web_search = web_search

        def build_llm(**kwargs):
            self.build_llm_kwargs = kwargs
            return self.model

        async def insert_run(session, thread_id, user_id):
            run_id = uuid.uuid4()
            self.runs[run_id] = thread_id
            return run_id

        async def select_run(session, run_id, user_id):
            if run_id not in self.runs or user_id != USER.user_id:
                raise MessageRunNotFoundError()
            return self.runs[run_id]

        async def get_agent(session, user_id, agent_id):
            if agent_id != AGENT_ID:
                raise AgentNotFoundError(agent_id)
            return self.agent_config

        @asynccontextmanager
        async def open_checkpointer():
            yield self.checkpointer

        async def registry(session):
            return ProviderKeyRegistry(
                [
                    ProviderKeyConfiguration(
                        id=uuid.uuid4(),
                        name="Fake",
                        base_url="",
                        langchain_con=self.con,
                        internal=False,
                        requires_api_key=False,
                        api_key_configured=False,
                        use_responses_api=self.use_responses_api,
                    )
                ]
            )

        self.spend = AsyncMock()
        patches = {
            endpoint: {
                "resolve_user_spend": self.spend,
                "select_all_provider_configurations": registry,
                "insert_message_thread": AsyncMock(
                    side_effect=lambda **_: uuid.uuid4()
                ),
                "insert_message_run_content": insert_run,
                "select_provider_model_uuid_by_model_id": AsyncMock(
                    return_value=uuid.uuid4()
                ),
                "get_agent_tools": get_tools,
                "open_checkpointer": open_checkpointer,
            },
            helpers: {
                "get_agent_configuration": get_agent,
                "select_message_run_thread_id_by_run_id": select_run,
                "open_checkpointer": open_checkpointer,
            },
            agent_module: {
                "build_llm": build_llm,
                "insert_message_run_usage": self.insert_usage,
                "langfuse_handler": BaseCallbackHandler(),
            },
        }
        for module, attributes in patches.items():
            for name, value in attributes.items():
                monkeypatch.setattr(module, name, value)
        monkeypatch.setattr(
            "api.v1.inference.helpers.model_config.models",
            AsyncMock(return_value=["vendor/model-1"]),
        )
        monkeypatch.setattr(
            "api.v1.inference.helpers.select_active_mcp_servers_by_user_id",
            AsyncMock(return_value=[SimpleNamespace(id=self.mcp_id)]),
        )

        self.app = FastAPI()
        self.app.include_router(endpoint.router, prefix="/api/v1")
        self.app.dependency_overrides[get_db_session] = lambda: self.session
        self.app.dependency_overrides[authenticate_bearer_user] = lambda: USER
        self.transport = httpx.ASGITransport(app=self.app)

    def script(self, *replies) -> None:
        self.model = FakeModel(script=list(replies), calls=[])

    async def post(self, **body) -> httpx.Response:
        async with httpx.AsyncClient(
            transport=self.transport, base_url="http://test"
        ) as client:
            return await client.post(
                "/api/v1/responses", json={"model": MODEL, "input": "hi", **body}
            )

    async def create(self, **body) -> dict[str, Any]:
        response = await self.post(**body)
        assert response.status_code == 200, response.text
        assert response.headers["content-type"] == "application/json"
        validate(response.json(), "ResponseResource")
        return response.json()

    async def stream(self, **body) -> list[dict[str, Any]]:
        response = await self.post(stream=True, **body)
        assert response.status_code == 200, response.text
        assert response.headers["content-type"].startswith("text/event-stream")
        return parse_sse(response.text)

    async def error(self, status_code: int, **body) -> dict[str, Any]:
        response = await self.post(**body)
        assert response.status_code == status_code, response.text
        error = response.json()["error"]
        assert response.json().keys() == {"error"}
        assert error.keys() == {"type", "code", "message", "param"}
        return error

    def model_input(self, model_call: int = -1):
        assert self.model
        return self.model.calls[model_call][0]

    def model_kwargs(self, model_call: int = -1):
        assert self.model
        return self.model.calls[model_call][1]


@pytest.fixture
def env(monkeypatch):
    return Env(monkeypatch)


def types(events) -> list[str]:
    return [e["type"].removeprefix("response.") for e in events]


class TestText:
    async def test_streams_text(self, env):
        env.script(text("Hel", "lo"))

        events = await env.stream()

        assert types(events) == [
            "created",
            "in_progress",
            "output_item.added",
            "content_part.added",
            "output_text.delta",
            "output_text.delta",
            "output_text.done",
            "content_part.done",
            "output_item.done",
            "completed",
        ]
        assert events[0]["response"]["output"] == []
        response = events[-1]["response"]
        assert response["output"][0]["content"][0]["text"] == "Hello"
        assert response["usage"] == {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
            "input_tokens_details": {"cached_tokens": 4},
            "output_tokens_details": {"reasoning_tokens": 2},
        }

    async def test_returns_the_same_response_without_streaming(self, env):
        env.script(text("Hello"))

        response = await env.create(metadata={"a": "b"}, temperature=0.2)

        assert response["status"] == "completed"
        assert response["completed_at"] >= response["created_at"]
        assert response["model"] == MODEL
        assert response["metadata"] == {"a": "b"}
        assert response["temperature"] == 0.2
        assert env.build_llm_kwargs["temperature"] == 0.2
        assert env.build_llm_kwargs["model"] == "vendor/model-1"

    async def test_streams_reasoning_before_text(self, env):
        reasoning = AIMessageChunk(
            content=[{"type": "reasoning", "reasoning": "Hmm", "index": 0}]
        )
        env.script([reasoning, *text("Hi")])

        events = await env.stream()

        output = events[-1]["response"]["output"]
        assert [i["type"] for i in output] == ["reasoning", "message"]
        assert output[0]["summary"] == [{"type": "summary_text", "text": "Hmm"}]
        assert "reasoning_summary_text.delta" in types(events)

    async def test_is_incomplete_when_cut_off(self, env):
        env.script(text("Once upon", finish_reason="length"))

        events = await env.stream(max_output_tokens=16)

        response = events[-1]["response"]
        assert events[-1]["type"] == "response.incomplete"
        assert response["incomplete_details"] == {"reason": "max_output_tokens"}
        assert response["output"][-1]["status"] == "incomplete"
        assert env.build_llm_kwargs["max_output_tokens"] == 16

    async def test_records_usage_and_commits_before_the_last_event(self, env):
        env.script(text("Hello"))

        await env.create()

        env.insert_usage.assert_awaited_once()
        usage = env.insert_usage.await_args.kwargs
        # Cached input tokens are priced separately, so they are not counted twice
        assert usage["input_token_count"] == 6
        assert usage["cache_read_token_count"] == 4
        assert usage["output_token_count"] == 5
        env.session.commit.assert_awaited_once()


class TestClientTools:
    async def test_call_ends_the_response(self, env):
        env.script(call("get_weather", "c1", '{"city":', '"Paris"}'))

        events = await env.stream(tools=[WEATHER])

        assert types(events) == [
            "created",
            "in_progress",
            "output_item.added",
            "function_call_arguments.delta",
            "function_call_arguments.delta",
            "function_call_arguments.done",
            "output_item.done",
            "completed",
        ]
        [item] = events[-1]["response"]["output"]
        assert item["call_id"] == "c1"
        assert item["name"] == "get_weather"
        assert item["arguments"] == '{"city":"Paris"}'
        assert events[2]["item"]["arguments"] == ""
        assert len(env.model.calls) == 1

    async def test_parallel_calls_and_text(self, env):
        env.script(
            [
                AIMessageChunk(content="Checking."),
                *call("get_weather", "c1", '{"city":"A"}', index=0),
                *call("get_weather", "c2", '{"city":"B"}', index=1),
            ]
        )

        response = (await env.stream(tools=[WEATHER]))[-1]["response"]

        assert [i["type"] for i in response["output"]] == [
            "message",
            "function_call",
            "function_call",
        ]
        assert [i.get("arguments") for i in response["output"]] == [
            None,
            '{"city":"A"}',
            '{"city":"B"}',
        ]

    async def test_same_index_for_every_call(self, env):
        env.script(
            [
                AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": "get_weather",
                            "id": f"c{i}",
                            "args": "{}",
                            "index": index,
                            "type": "tool_call_chunk",
                        }
                    ],
                )
                for i, index in enumerate([None, None])
            ]
        )

        response = await env.create(tools=[WEATHER])

        assert [i["call_id"] for i in response["output"]] == ["c0", "c1"]

    async def test_call_without_arguments_returns_valid_json(self, env):
        env.script(call("ping", "c1"))

        response = (await env.stream(tools=[{"type": "function", "name": "ping"}]))[-1][
            "response"
        ]

        assert response["output"][0]["arguments"] == "{}"

    async def test_continues_with_previous_response_id(self, env):
        env.script(call("get_weather", "c1", '{"city":"Paris"}'), text("Sunny"))
        first = await env.create(tools=[WEATHER])

        second = await env.create(
            previous_response_id=first["id"],
            tools=[WEATHER],
            input=[{"type": "function_call_output", "call_id": "c1", "output": "20C"}],
        )

        assert second["previous_response_id"] == first["id"]
        assert [i["type"] for i in second["output"]] == ["message"]
        human, ai, result = env.model_input()
        assert (human.text, result.text) == ("hi", "20C")
        assert ai.tool_calls[0]["id"] == result.tool_call_id == "c1"
        assert result.name == "get_weather"

    async def test_continues_with_the_full_history(self, env):
        """What clients that don't use previous_response_id do."""
        env.script(call("get_weather", "c1", '{"city":"Paris"}'), text("Sunny"))
        first = await env.create(tools=[WEATHER], store=False)

        second = await env.create(
            store=False,
            tools=[WEATHER],
            input=[
                {"role": "user", "content": "hi"},
                *first["output"],
                {"type": "function_call_output", "call_id": "c1", "output": "20C"},
            ],
        )

        assert second["status"] == "completed"
        assert [m.type for m in env.model_input()] == ["human", "ai", "tool"]

    async def test_cut_off_call_is_incomplete_and_can_be_followed_up(self, env):
        cut_off = AIMessageChunk(
            content="", response_metadata={"finish_reason": "length"}
        )
        env.script([*call("get_weather", "c1", '{"city":'), cut_off], text("OK"))

        first = await env.create(tools=[WEATHER])
        await env.create(previous_response_id=first["id"], input="go on")

        assert first["status"] == "incomplete"
        assert first["output"][0]["status"] == "incomplete"
        assert not any(getattr(m, "tool_calls", None) for m in env.model_input())


class TestServerTools:
    async def test_runs_the_tools_of_an_agent(self, env):
        env.script(
            [
                *call("web_search", "s1", '{"query":"x"}'),
                AIMessageChunk(content="", usage_metadata=USAGE),
            ],
            text("Found it"),
        )

        events = await env.stream(model=f"agent/{AGENT_ID}")

        response = events[-1]["response"]
        tool_item, message = response["output"]
        assert tool_item["type"] == "synapse:tool_call"
        assert tool_item["name"] == "web_search"
        assert tool_item["arguments"] == '{"query":"x"}'
        assert tool_item["output"] == "results for x"
        assert tool_item["is_error"] is False
        assert message["content"][0]["text"] == "Found it"
        # The usage of both model calls is added up
        assert response["usage"]["total_tokens"] == 30
        assert env.server_calls == ["x"]

    async def test_reports_a_failing_tool_without_failing_the_response(self, env):
        env.script(call("web_search", "s1", '{"query":"fail"}'), text("Sorry"))

        response = await env.create(model=f"agent/{AGENT_ID}")

        assert response["status"] == "completed"
        assert response["output"][0]["is_error"] is True

    async def test_mixed_with_a_client_tool(self, env):
        env.script(
            [
                *call("web_search", "s1", '{"query":"x"}', index=0),
                *call("get_weather", "c1", '{"city":"A"}', index=1),
            ],
            text("Done"),
        )
        model = f"agent/{AGENT_ID}"

        first = (await env.stream(model=model, tools=[WEATHER]))[-1]["response"]

        # The server tool ran, but the model was not called again without the client's
        assert len(env.model.calls) == 1
        assert {i["type"]: i["status"] for i in first["output"]} == {
            "function_call": "completed",
            "synapse:tool_call": "completed",
        }

        output = {"type": "function_call_output", "call_id": "c1", "output": "20C"}
        await env.create(
            model=model,
            tools=[WEATHER],
            previous_response_id=first["id"],
            input=[output],
        )

        _, _, ai, *results = env.model_input()
        assert [c["id"] for c in ai.tool_calls] == ["s1", "c1"]
        assert {r.tool_call_id: r.text for r in results} == {
            "s1": "results for x",
            "c1": "20C",
        }
        assert env.server_calls == ["x"]

        # The same, with the output sent back instead of previous_response_id
        env.script(text("Done"))
        await env.create(
            model=model,
            tools=[WEATHER],
            input=[{"role": "user", "content": "hi"}, *first["output"], output],
        )

        assert [m.type for m in env.model_input()] == [
            "system",
            "human",
            "ai",
            "tool",
            "tool",
        ]

    async def test_instructions_and_settings_extend_the_agent(self, env):
        env.script(text("Hi"))

        response = await env.create(
            model=f"agent/{AGENT_ID}", instructions="Be brief.", top_p=0.5
        )

        assert env.model_input()[0].text == "You are an agent.\n\nBe brief."
        assert env.build_llm_kwargs["temperature"] == 0.3
        assert env.build_llm_kwargs["top_p"] == 0.5
        assert response["temperature"] == 0.3


class TestServerToolsOfAModel:
    async def test_runs_the_tool(self, env):
        env.script(call("web_search", "c1", '{"query": "x"}'), text("Done"))
        events = await env.stream(tools=[{"type": "synapse:web_search"}])

        assert env.server_calls == ["x"]
        response = events[-1]["response"]
        assert response["tools"] == [{"type": "synapse:web_search"}]
        item = response["output"][0]
        assert (item["type"], item["output"]) == ("synapse:tool_call", "results for x")

    async def test_no_tools_by_default(self, env):
        env.script(text("ok"))
        await env.create()
        assert env.tool_kwargs["mcp_ids"] == []
        assert not any(
            env.tool_kwargs[k]
            for k in (
                "web_search",
                "user_vs_files",
                "user_vs_memories",
                "user_vs_skills",
            )
        )

    @pytest.mark.parametrize(
        ("type_", "argument"),
        [
            ("synapse:web_search", "web_search"),
            ("synapse:file_search", "user_vs_files"),
            ("synapse:memory_search", "user_vs_memories"),
            ("synapse:skill_search", "user_vs_skills"),
        ],
    )
    async def test_selects_only_the_given_tool(self, env, type_, argument):
        env.script(text("ok"))
        await env.create(tools=[{"type": type_}])
        assert [k for k, v in env.tool_kwargs.items() if v is True] == [argument]

    async def test_mcp_server_the_user_has_access_to(self, env):
        env.script(text("ok"))
        mcp = {"type": "synapse:mcp", "id": str(env.mcp_id)}
        await env.create(tools=[mcp, mcp])
        assert env.tool_kwargs["mcp_ids"] == [env.mcp_id]

    async def test_rejects_mcp_server_without_access(self, env):
        env.script(text("unused"))
        mcp_id = str(uuid.uuid4())
        error = await env.error(403, tools=[{"type": "synapse:mcp", "id": mcp_id}])
        assert mcp_id in error["message"]
        assert env.tool_kwargs == {}

    async def test_rejects_them_for_an_agent(self, env):
        env.script(text("unused"))
        error = await env.error(
            400, model=f"agent/{AGENT_ID}", tools=[{"type": "synapse:file_search"}]
        )
        assert error["param"] == "tools"

    async def test_none_removes_them(self, env):
        env.script(text("ok"))
        await env.create(tools=[{"type": "synapse:web_search"}], tool_choice="none")
        assert "tools" not in env.model.calls[0][1]

    async def test_top_k(self, env):
        env.script(text("ok"))
        await env.create(top_k=20)
        assert env.build_llm_kwargs["top_k"] == 20


class TestPreviousResponse:
    async def test_can_be_continued_twice_without_changing_it(self, env):
        env.script(text("A"), text("B"), text("C"))
        first = await env.create(input="one")
        await env.create(input="two", previous_response_id=first["id"])
        await env.create(input="three", previous_response_id=first["id"])

        assert [m.text for m in env.model_input()] == ["one", "A", "three"]

    async def test_does_not_keep_instructions_but_keeps_system_messages(self, env):
        env.script(text("A"), text("B"))
        first = await env.create(
            instructions="Only now.",
            input=[
                {"role": "developer", "content": "Always."},
                {"role": "user", "content": "hi"},
            ],
        )
        assert env.model_input()[0].text == "Only now.\n\nAlways."

        await env.create(input="two", previous_response_id=first["id"])

        system, *rest = env.model_input()
        assert isinstance(system, SystemMessage)
        assert system.text == "Always."
        assert [m.type for m in rest] == ["human", "ai", "human"]

    async def test_not_stored_response_is_not_found(self, env):
        env.script(text("A"))
        first = await env.create(store=False)
        assert first["store"] is False

        error = await env.error(400, previous_response_id=first["id"])

        assert error["code"] == "previous_response_not_found"
        assert error["param"] == "previous_response_id"
        env.insert_usage.assert_awaited_once()

    @pytest.mark.parametrize("response_id", ["resp_nope", f"resp_{uuid.uuid4().hex}"])
    async def test_unknown_response_is_not_found(self, env, response_id):
        error = await env.error(400, previous_response_id=response_id)

        assert error["code"] == "previous_response_not_found"


class TestInput:
    async def test_converts_every_message_type(self, env):
        env.script(text("ok"))
        png = "data:image/png;base64,iVBORw0KGgo="

        await env.create(
            input=[
                {"type": "message", "role": "user", "content": "one"},
                {"type": "reasoning", "summary": []},
                {
                    "type": "message",
                    "role": "assistant",
                    "phase": "commentary",
                    "content": [{"type": "output_text", "text": "two"}],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "three"},
                        {"type": "input_image", "image_url": png},
                        {
                            "type": "input_file",
                            "filename": "a.pdf",
                            "file_data": "data:application/pdf;base64,AAAA",
                        },
                    ],
                },
            ]
        )

        first, second, third = env.model_input()
        assert isinstance(first, HumanMessage)
        assert isinstance(second, AIMessage)
        assert third.content == [
            {"type": "text", "text": "three"},
            {"type": "image_url", "image_url": {"url": png}},
            {
                "type": "file",
                "base64": "AAAA",
                "mime_type": "application/pdf",
                "filename": "a.pdf",
            },
        ]

    @pytest.mark.parametrize(
        "item, message",
        [
            ({"type": "item_reference", "id": "msg_1"}, "Item references"),
            ({"id": "msg_1"}, "Item references"),
            ({"type": "compaction", "encrypted_content": "x"}, "Compaction"),
            (
                {"type": "function_call_output", "call_id": "c1", "output": "x"},
                "No tool call found",
            ),
            (
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "f",
                    "arguments": "{}",
                },
                "No tool output found",
            ),
            (
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "f",
                    "arguments": "[",
                },
                "must be a JSON object",
            ),
        ],
    )
    async def test_rejects_items_it_cannot_use(self, env, item, message):
        error = await env.error(400, input=[item])

        assert error["type"] == "invalid_request"
        assert error["param"] == "input"
        assert message in error["message"]

    @pytest.mark.parametrize("url", ["/etc/passwd", "file:///etc/passwd", "gs://a/b"])
    async def test_rejects_image_urls_with_other_schemes(self, env, url):
        content = [{"type": "input_image", "image_url": url}]

        await env.error(400, input=[{"role": "user", "content": content}])

    @pytest.mark.parametrize("con", [LangChainCon.GOOGLE, LangChainCon.OLLAMA])
    async def test_never_lets_langchain_download_urls(self, env, con):
        """Also not URLs in the history, that another Provider accepted."""
        content = [{"type": "input_image", "image_url": "http://10.0.0.1/admin"}]
        env.script(text("ok"))
        first = await env.create(input=[{"role": "user", "content": content}])

        env.con = con
        await env.error(400, input=[{"role": "user", "content": content}])
        await env.error(400, input="again", previous_response_id=first["id"])


class TestSettings:
    async def test_forced_tool_is_only_forced_once(self, env):
        env.script(call("web_search", "s1", '{"query":"x"}'), text("Done"))

        await env.create(model=f"agent/{AGENT_ID}", tool_choice="required")

        assert env.model_kwargs(0)["tool_choice"] == "any"
        assert env.model_kwargs(1).get("tool_choice") is None

    async def test_none_removes_all_tools(self, env):
        env.script(text("Hi"))

        await env.create(model=f"agent/{AGENT_ID}", tools=[WEATHER], tool_choice="none")

        assert "tools" not in env.model_kwargs()

    async def test_allowed_tools_is_a_hard_constraint(self, env):
        env.script(call("web_search", "s1", '{"query":"x"}'), text("Hi"))
        choice = {
            "type": "allowed_tools",
            "mode": "auto",
            "tools": [{"type": "function", "name": "get_weather"}],
        }

        response = await env.create(
            model=f"agent/{AGENT_ID}", tools=[WEATHER], tool_choice=choice
        )

        assert env.model_kwargs(0)["tools"] == ["get_weather"]
        # The model called it anyway
        assert env.server_calls == []
        assert response["output"][0]["is_error"] is True
        assert response["tool_choice"] == choice

    async def test_passes_on_json_schema_and_openai_settings(self, env):
        env.script(text("{}"))
        schema = {"type": "object", "properties": {}}

        response = await env.create(
            text={
                "format": {"type": "json_schema", "name": "out", "schema": schema},
                "verbosity": "low",
            },
            reasoning={"effort": "low", "summary": "auto"},
            presence_penalty=0.5,
        )

        kwargs = env.model_kwargs()
        assert kwargs["response_format"] == {
            "type": "json_schema",
            "json_schema": {"name": "out", "schema": {**schema, "title": "out"}},
        }
        assert kwargs["reasoning_effort"] == "low"
        assert kwargs["presence_penalty"] == 0.5
        assert response["reasoning"] == {"effort": "low", "summary": None}
        assert response["text"]["format"]["name"] == "out"

    async def test_reports_settings_that_are_not_applied(self, env):
        env.con = LangChainCon.OLLAMA
        env.script(text("Hi"))

        response = await env.create(
            tools=[WEATHER], parallel_tool_calls=False, reasoning={"effort": "low"}
        )

        assert response["parallel_tool_calls"] is True
        assert response["reasoning"] is None
        assert "parallel_tool_calls" not in env.model_kwargs()

    @pytest.mark.parametrize(
        "body, param",
        [
            ({"background": True}, "background"),
            ({"max_tool_calls": 1}, "max_tool_calls"),
            ({"top_logprobs": 2}, "top_logprobs"),
            ({"include": ["message.output_text.logprobs"]}, "include"),
            ({"temperature": 9}, "temperature"),
            ({"tools": [WEATHER, WEATHER]}, "tools"),
            ({"tool_choice": "required"}, "tool_choice"),
        ],
    )
    async def test_rejects_what_it_cannot_apply(self, env, body, param):
        error = await env.error(400, **body)

        assert error["type"] == "invalid_request"
        assert error["param"] == param


class TestErrors:
    @pytest.mark.parametrize(
        "model", ["gpt", "Fake/", "Other/x", "agent/nope", f"agent/{uuid.uuid4()}"]
    )
    async def test_unknown_model(self, env, model):
        error = await env.error(404, model=model)

        assert (error["type"], error["code"]) == ("not_found", "model_not_found")

    async def test_http_exceptions_are_converted(self, env):
        env.spend.side_effect = HTTPException(status_code=429, detail="Limit reached")

        error = await env.error(429)

        assert error["type"] == "too_many_requests"
        assert error["message"] == "Limit reached"

    async def test_failure_during_the_stream(self, env):
        env.script([AIMessageChunk(content="Hel"), RuntimeError("secret detail")])

        events = await env.stream()

        assert types(events)[-2:] == ["error", "failed"]
        response = events[-1]["response"]
        assert response["status"] == "failed"
        assert response["error"]["code"] == "server_error"
        assert response["output"][0]["status"] == "incomplete"
        assert "secret" not in json.dumps(events)
        env.insert_usage.assert_awaited_once()

    async def test_failure_without_streaming(self, env):
        env.script([httpx.ConnectError("no route")])

        error = await env.error(503)

        assert error["message"] == "Unable to connect to Provider"

    async def test_missing_key(self, env):
        del env.app.dependency_overrides[authenticate_bearer_user]

        error = await env.error(401)

        assert error["message"] == "Missing API Key"

    @pytest.mark.parametrize(
        "headers", [{"Authorization": "Bearer key-1"}, {"X-API-Key": "key-1"}]
    )
    async def test_accepts_key_in_both_headers(self, monkeypatch, headers):
        select = AsyncMock(return_value="client")
        monkeypatch.setattr(auth_client, "select_client_identity_by_api_key", select)
        app = FastAPI()
        app.dependency_overrides[get_db_session] = lambda: None

        @app.get("/")
        async def route(
            client=auth_client.Depends(auth_client.authenticate_bearer_client),
        ):
            return client

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/", headers=headers)

        assert response.json() == "client"
        select.assert_awaited_once_with(session=None, api_key="key-1")


class TestOpenAIClient:
    """An existing client, as an independent check that the format is understood."""

    @pytest.fixture
    def client(self, env):
        return AsyncOpenAI(
            api_key="key",
            base_url="http://test/api/v1",
            http_client=httpx.AsyncClient(transport=env.transport),
        )

    async def test_create(self, env, client):
        env.script(text("Hello"))

        response = await client.responses.create(model=MODEL, input="hi")

        assert response.output_text == "Hello"

    async def test_stream_with_tool_loop(self, env, client):
        env.script(call("get_weather", "c1", '{"city":"Paris"}'), text("Sun", "ny"))

        async with client.responses.stream(
            model=MODEL, input="hi", tools=[WEATHER]
        ) as stream:
            first = await stream.get_final_response()
        [tool_call] = first.output
        assert json.loads(tool_call.arguments) == {"city": "Paris"}

        async with client.responses.stream(
            model=MODEL,
            previous_response_id=first.id,
            tools=[WEATHER],
            input=[
                {
                    "type": "function_call_output",
                    "call_id": tool_call.call_id,
                    "output": "20C",
                }
            ],
        ) as stream:
            deltas = [
                e.delta async for e in stream if e.type == "response.output_text.delta"
            ]
            second = await stream.get_final_response()

        assert deltas == ["Sun", "ny"]
        assert second.output_text == "Sunny"
        assert isinstance(env.model_input()[-1], ToolMessage)
