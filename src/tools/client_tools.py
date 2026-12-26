"""Tools that the client runs itself, such as shell commands on the user's machine.

The tools are bound to the model like any other tool. When the model calls one,
OpenResponsesMiddleware ends the run instead of running it, and the client sends the
tool's result with its next request.
"""

from typing import Any

from langchain_core.tools import StructuredTool

from api.v1.inference.models import ClientToolCreate


class ClientToolCalledError(RuntimeError):
    """Raised if a client tool is run on the server, which must never happen."""


def build_client_tool(spec: ClientToolCreate) -> StructuredTool:
    """Returns a tool with the client's schema, so it can be bound to the model.

    The tool is never run: OpenResponsesMiddleware intercepts its calls.
    """

    async def _never_run(**_: Any) -> str:
        raise ClientToolCalledError(f"Client tool '{spec.name}' was run on the server.")

    return StructuredTool(
        name=spec.name,
        description=spec.description,
        args_schema=spec.input_schema,
        coroutine=_never_run,
    )
