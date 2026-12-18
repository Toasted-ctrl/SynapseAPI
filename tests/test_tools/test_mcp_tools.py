import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from database.mcp_servers import MCPServerRecord
from tools.mcp_tools import MCPUnavailableError, get_mcp_tools, url_connection


class TestUrlConnection:
    @pytest.mark.parametrize(
        ("transport", "expected"),
        [
            ("sse", "sse"),
            ("streamable_http", "streamable_http"),
            ("streamable-http", "streamable_http"),
            ("http", "streamable_http"),
            ("websocket", "websocket"),
        ],
    )
    def test_builds_connection(self, transport, expected):
        """Test that supported transports (and aliases) map to the library's transport."""
        assert url_connection(url="http://mcp", transport=transport) == {
            "url": "http://mcp",
            "transport": expected,
        }

    @pytest.mark.parametrize("transport", ["stdio", "", "custom-transport"])
    def test_rejects_unsupported_transport(self, transport):
        """Test that non URL based or unknown transports raise ValueError."""
        with pytest.raises(ValueError, match="Unsupported MCP transport"):
            url_connection(url="http://mcp", transport=transport)


def mcp_record(name: str, transport: str = "streamable_http") -> MCPServerRecord:
    return MCPServerRecord(
        id=uuid.uuid4(), name=name, url=f"http://{name}", transport=transport
    )


@pytest.mark.asyncio
class TestGetMcpTools:
    async def test_returns_tools_from_multiple_mcps(self):
        """Test fetching tools from multiple MCP configurations."""
        search, files = mcp_record("search"), mcp_record("files", transport="sse")
        mock_tool_1, mock_tool_2 = MagicMock(), MagicMock()

        with (
            patch(
                "tools.mcp_tools.select_active_mcps_by_mcp_ids",
                AsyncMock(return_value=[search, files]),
            ),
            patch("tools.mcp_tools.MultiServerMCPClient") as mock_client_class,
        ):
            mock_client = MagicMock()
            mock_client.get_tools = AsyncMock(
                side_effect=[[mock_tool_1], [mock_tool_2]]
            )
            mock_client_class.return_value = mock_client

            result = await get_mcp_tools(
                session=MagicMock(), mcp_ids=[search.id, files.id]
            )

        assert result == [mock_tool_1, mock_tool_2]
        assert [
            c.kwargs["server_name"] for c in mock_client.get_tools.call_args_list
        ] == ["search", "files"]
        assert mock_client_class.call_args.kwargs["connections"] == {
            "search": {"url": "http://search/mcp", "transport": "streamable_http"},
            "files": {"url": "http://files/mcp", "transport": "sse"},
        }

    async def test_returns_empty_tools_with_no_mcps(self):
        """Test that empty mcp_ids returns an empty list without creating a client."""
        with (
            patch("tools.mcp_tools.select_active_mcps_by_mcp_ids") as mock_lookup,
            patch("tools.mcp_tools.MultiServerMCPClient") as mock_client_class,
        ):
            result = await get_mcp_tools(session=MagicMock(), mcp_ids=[])

        assert result == []
        mock_lookup.assert_not_called()
        mock_client_class.assert_not_called()

    async def test_raises_mcp_unavailable_naming_failed_servers(self):
        """Test that a failing MCP raises MCPUnavailableError naming only that MCP."""
        search, files = mcp_record("search"), mcp_record("files", transport="sse")

        with (
            patch(
                "tools.mcp_tools.select_active_mcps_by_mcp_ids",
                AsyncMock(return_value=[search, files]),
            ),
            patch("tools.mcp_tools.MultiServerMCPClient") as mock_client_class,
        ):
            mock_client = MagicMock()
            mock_client.get_tools = AsyncMock(
                side_effect=[
                    [MagicMock()],
                    ExceptionGroup("boom", [RuntimeError("Session terminated")]),
                ]
            )
            mock_client_class.return_value = mock_client

            with pytest.raises(MCPUnavailableError) as exc_info:
                await get_mcp_tools(session=MagicMock(), mcp_ids=[search.id, files.id])

        assert exc_info.value.names == ["files"]
        assert "files" in str(exc_info.value)
        assert "search" not in str(exc_info.value)

    async def test_skips_disabled_or_deleted_mcps(self):
        """Test that MCPs missing from the active lookup are skipped, not fatal."""
        search = mcp_record("search")
        gone = uuid.uuid4()
        tool = MagicMock()

        with (
            patch(
                "tools.mcp_tools.select_active_mcps_by_mcp_ids",
                AsyncMock(return_value=[search]),
            ),
            patch("tools.mcp_tools.MultiServerMCPClient") as mock_client_class,
        ):
            mock_client = MagicMock()
            mock_client.get_tools = AsyncMock(return_value=[tool])
            mock_client_class.return_value = mock_client

            result = await get_mcp_tools(session=MagicMock(), mcp_ids=[search.id, gone])

        assert result == [tool]
        assert list(mock_client_class.call_args.kwargs["connections"]) == ["search"]

    async def test_returns_empty_when_all_mcps_unavailable(self):
        """Test that no client is created when every MCP is disabled or deleted."""
        with (
            patch(
                "tools.mcp_tools.select_active_mcps_by_mcp_ids",
                AsyncMock(return_value=[]),
            ),
            patch("tools.mcp_tools.MultiServerMCPClient") as mock_client_class,
        ):
            result = await get_mcp_tools(session=MagicMock(), mcp_ids=[uuid.uuid4()])

        assert result == []
        mock_client_class.assert_not_called()

    async def test_fetches_all_mcps_in_one_query(self):
        """Test that MCP configs are fetched with a single lookup, not one query per
        MCP run concurrently on the same session (which AsyncSession does not allow)."""
        search, files = mcp_record("search"), mcp_record("files")
        session = MagicMock()

        with (
            patch(
                "tools.mcp_tools.select_active_mcps_by_mcp_ids",
                AsyncMock(return_value=[search, files]),
            ) as mock_lookup,
            patch("tools.mcp_tools.MultiServerMCPClient") as mock_client_class,
        ):
            mock_client_class.return_value.get_tools = AsyncMock(return_value=[])

            await get_mcp_tools(session=session, mcp_ids=[search.id, files.id])

        mock_lookup.assert_awaited_once_with(
            session=session, mcp_ids=[search.id, files.id]
        )
