import pytest

from api.v1.inference.models import ClientToolCreate
from tools.client_tools import ClientToolCalledError, build_client_tool

BASH = ClientToolCreate(
    name="bash",
    description="Runs a shell command on the user's machine.",
    input_schema={
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
)


class TestBuildClientTool:
    def test_uses_client_schema(self):
        tool = build_client_tool(BASH)

        assert tool.name == "bash"
        assert tool.description == BASH.description
        assert tool.args_schema == BASH.input_schema

    @pytest.mark.asyncio
    async def test_raises_if_run_on_server(self):
        tool = build_client_tool(BASH)

        with pytest.raises(ClientToolCalledError):
            await tool.coroutine(command="ls")
