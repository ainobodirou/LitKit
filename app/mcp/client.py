from collections.abc import AsyncIterator, Collection, Sequence
from contextlib import asynccontextmanager

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

from app.config import Settings
from app.mcp.tools import CALENDAR_TOOLS

def create_mcp_client(settings: Settings) -> MultiServerMCPClient:
    return MultiServerMCPClient(
        {
            "calendar": {
                "transport": "stdio",
                "command": settings.calendar_mcp_executable,
                "args": ["--yes", settings.calendar_mcp_package, "start"],
                "env": {
                    "GOOGLE_OAUTH_CREDENTIALS": str(settings.google_oauth_credentials.resolve()),
                    "GOOGLE_CALENDAR_MCP_TOKEN_PATH": str(
                        settings.google_calendar_mcp_token_path.resolve()
                    ),
                    "ENABLED_TOOLS": ",".join(CALENDAR_TOOLS),
                },
            }
        }
    )


@asynccontextmanager
async def open_mcp_tools(
    client: MultiServerMCPClient,
    server_name: str,
    *,
    approved_tool_ids: Collection[str],
) -> AsyncIterator[Sequence[BaseTool]]:
    allowed = frozenset(approved_tool_ids)
    async with client.session(server_name) as session:
        tools = await load_mcp_tools(session)
        yield [tool for tool in tools if tool.name in allowed]

