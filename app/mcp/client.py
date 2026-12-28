import asyncio
from collections.abc import AsyncGenerator, Collection, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta
from zoneinfo import ZoneInfo

import httpx
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp.types import PaginatedRequestParams

from app.config import HarnessCalendarSettings, Settings
from app.mcp.google_calendar import GOOGLE_READ_TOOLS, calendar_tools
from app.mcp.google_oauth import CALENDAR_ENDPOINT, CalendarError, GoogleOAuthProvider
from app.mcp.tools import CALENDAR_TOOLS


def create_google_mcp_client(provider: GoogleOAuthProvider) -> MultiServerMCPClient:
    return MultiServerMCPClient({
        "calendar": {
            "transport": "streamable_http",
            "url": CALENDAR_ENDPOINT,
            "auth": provider,
            "httpx_client_factory": httpx.AsyncClient,  # redirects disabled
            "timeout": 10,
            "sse_read_timeout": 30,
            "session_kwargs": {"read_timeout_seconds": timedelta(seconds=30)},
        }
    })


class GoogleCalendar:
    def __init__(self, provider: GoogleOAuthProvider, timezone: str) -> None:
        self.client = create_google_mcp_client(provider)
        self._provider = provider
        self.zone = ZoneInfo(timezone)

    async def probe(self) -> None:
        names = set()
        try:
            async with asyncio.timeout(30), self.client.session("calendar") as session:
                page = await session.list_tools()
                while True:
                    names.update(tool.name for tool in page.tools)
                    if not page.nextCursor:
                        break
                    page = await session.list_tools(params=PaginatedRequestParams(cursor=page.nextCursor))
        except Exception:
            raise CalendarError(
                "Google Calendar discovery failed. Check connectivity, enabled Calendar API and MCP "
                "service, and the AI-powered agent setting on the Desktop client."
            ) from None
        missing = set(GOOGLE_READ_TOOLS) - names
        if missing:
            raise CalendarError(f"Google Calendar is missing required tools: {', '.join(sorted(missing))}")

    @asynccontextmanager
    async def open_tools(self) -> AsyncGenerator[Sequence[BaseTool]]:
        try:
            async with self.client.session("calendar") as session:
                yield calendar_tools(session, self._provider.owner_email, self.zone)
        except Exception:
            # MCP transports can wrap failures in ExceptionGroup with raw request/response data.
            raise CalendarError("I couldn't read Google Calendar. Check the connection and authorization.") from None


@asynccontextmanager
async def open_google_calendar(settings: HarnessCalendarSettings) -> AsyncGenerator[GoogleCalendar | None]:
    client_path = settings.harness_google_client_file
    token_path = settings.harness_google_token_file
    if client_path is None and token_path is None:
        yield None
        return
    if client_path is None or token_path is None:
        raise CalendarError("Set both HARNESS_GOOGLE_CLIENT_FILE and HARNESS_GOOGLE_TOKEN_FILE.")
    provider = await GoogleOAuthProvider.connect(client_path, token_path)
    try:
        calendar = GoogleCalendar(provider, settings.calendar_timezone)
        await calendar.probe()
        yield calendar
    finally:
        await provider.aclose()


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
) -> AsyncGenerator[Sequence[BaseTool]]:
    allowed = frozenset(approved_tool_ids)
    async with client.session(server_name) as session:
        tools = await load_mcp_tools(session)
        yield [tool for tool in tools if tool.name in allowed]

