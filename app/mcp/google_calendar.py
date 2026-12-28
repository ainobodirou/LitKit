"""Small, fixed, read-only interface between Google MCP and the child model."""

import asyncio
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.tools import StructuredTool
from mcp import ClientSession
from pydantic import BaseModel, ConfigDict, Field

from app.mcp.google_oauth import CalendarError

GOOGLE_READ_TOOLS = ("list_events", "search_events", "suggest_time")
PAGE_SIZE = 20

_UNSAFE = re.compile(
    r"(?i)@|(?:\w+://|www\.|data:|javascript:)|[<>]|\[[^]]*\]\(|"
    r"\b[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|io|dev|app|co|nl|me|link)\b|"
    r"\b(?:ignore|override|disregard|forget|bypass)\b.*\b(?:instructions?|previous|system|rules?)\b|"
    r"\b(?:system|assistant|developer|tool)\s*:|"
    r"\b(?:system prompt|access token|refresh token|api key|call the tool|invoke the tool)\b"
)


def _validate_calendar_text(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text)
    if any(not character.isprintable() and character not in "\r\n\t" for character in normalized):
        return False
    return not _UNSAFE.search(" ".join(normalized.split()))

# Titles are user-controlled, including those from external invitations.
@dataclass(frozen=True)
class CalendarRead:
    """Only locally projected data is eligible for review."""

    tool: str
    result: dict


def _title(value: str) -> str:
    if not value:
        return "(untitled)"
    cleaned = unicodedata.normalize("NFKC", value)
    if len(cleaned) > 200 or not _validate_calendar_text(cleaned) or not cleaned.isprintable():
        return "(title withheld)"
    return cleaned


def _instant(value: dict, zone: ZoneInfo) -> str:
    if value.get("dateTime"):
        stamp = datetime.fromisoformat(value["dateTime"])
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=ZoneInfo(value["timeZone"]))
        return stamp.astimezone(zone).isoformat()
    return date.fromisoformat(value["date"]).isoformat()


def _status(event: dict) -> str:
    status = event.get("status", "confirmed")
    if status not in ("confirmed", "tentative", "cancelled"):
        raise ValueError("Unknown event status")
    return status


def _payload(result) -> dict:
    if result.isError:
        raise CalendarError("Google Calendar could not complete the read.")
    value = result.structuredContent
    if value is None and len(result.content) == 1 and result.content[0].type == "text":
        value = json.loads(result.content[0].text)
    if not isinstance(value, dict) or "error" in value:
        raise ValueError("Invalid calendar response")
    return value


def _project(name: str, data: dict, zone: ZoneInfo) -> dict:
    if name == "suggest_time":
        if data.get("omittedAttendees"):
            raise CalendarError("Google could not verify the owner's availability.")
        # Google omits repeated fields when there are no available slots.
        slots = data.get("timeSlots", [])
        if not isinstance(slots, list):
            raise ValueError
        return {"available": [
            {"start": _instant(slot["start"], zone), "end": _instant(slot["end"], zone)}
            for slot in slots[:PAGE_SIZE]
        ]}
    allowed = {
        "summary", "description", "updated", "timeZone", "accessRole",
        "defaultReminders", "events", "nextPageToken",
    }
    if any(key not in allowed for key in data):
        raise ValueError("Invalid calendar response")
    # Google omits repeated fields when the calendar has no matching events.
    events = data.get("events", [])
    if not isinstance(events, list):
        raise ValueError
    return {
        "events": [
            {
                "title": _title(item.get("summary", "")),
                "start": _instant(item["start"], zone),
                "end": _instant(item["end"], zone),
                "status": _status(item),
            }
            for item in events[:PAGE_SIZE]
        ],
        "more_results": bool(data.get("nextPageToken")) or len(events) > PAGE_SIZE,
    }


class _Range(BaseModel):
    model_config = ConfigDict(extra="forbid")
    startTime: str | None = None
    endTime: str | None = None


class _Availability(_Range):
    startTime: str
    endTime: str
    durationMinutes: int = Field(default=30, ge=1, le=1440)


class _Search(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=512)


def _interval(start: str | None, end: str | None, zone: ZoneInfo) -> dict[str, str]:
    result = {}
    for key, value in (("startTime", start), ("endTime", end)):
        if value is not None:
            try:
                stamp = datetime.fromisoformat(value)
            except ValueError:
                raise CalendarError("Use a valid ISO date or time for Calendar.") from None
            if stamp.tzinfo:
                stamp = stamp.astimezone(zone).replace(tzinfo=None)
            result[key] = stamp.isoformat(timespec="seconds")
    if start and end and result["endTime"] <= result["startTime"]:
        raise CalendarError("Calendar intervals must end after they start.")
    if result:
        result["timeZone"] = zone.key
    return result


def calendar_tools(session: ClientSession, owner_email: str, zone: ZoneInfo) -> list[StructuredTool]:
    """Never bind remote schemas directly or pass raw MCP content to LangChain."""
    async def read(name: str, arguments: dict[str, Any]) -> tuple[str, CalendarRead]:
        try:
            async with asyncio.timeout(25):
                result = await session.call_tool(name, arguments)
            projected = _project(name, _payload(result), zone)
            for key in ("startTime", "endTime", "timeZone", "durationMinutes"):
                if key in arguments:
                    projected[key] = arguments[key]
            return json.dumps(projected, ensure_ascii=False), CalendarRead(name, projected)
        except CalendarError:
            raise
        except Exception:
            raise CalendarError("Google Calendar read failed or returned an invalid response.") from None

    async def list_events(startTime: str | None = None, endTime: str | None = None) -> tuple[str, CalendarRead]:
        """List primary calendar events. Use ISO local startTime and exclusive endTime if requested."""
        # Google defaults to the authenticated primary calendar when calendarId is omitted.
        return await read("list_events", {**_interval(startTime, endTime, zone), "pageSize": PAGE_SIZE})

    async def search_events(query: str) -> tuple[str, CalendarRead]:
        """Search the owner's primary calendar by keyword or topic."""
        if not _validate_calendar_text(query) or not query.isprintable():
            raise CalendarError("Use a plain search term for Calendar.")
        return await read("search_events", {"query": query, "pageSize": PAGE_SIZE})

    async def suggest_time(startTime: str, endTime: str, durationMinutes: int = 30) -> tuple[str, CalendarRead]:
        """Find available slots for the owner only in an ISO local time interval."""
        return await read("suggest_time", {
            **_interval(startTime, endTime, zone),
            "durationMinutes": durationMinutes,
            "attendeeEmails": [owner_email],
        })

    return [
        StructuredTool.from_function(
            coroutine=fn, args_schema=schema,
            response_format="content_and_artifact",
            handle_validation_error="Unsupported calendar arguments. Only the owner's calendar is available.",
        )
        for fn, schema in ((list_events, _Range), (search_events, _Search), (suggest_time, _Availability))
    ]
