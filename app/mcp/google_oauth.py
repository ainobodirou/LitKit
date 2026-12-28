"""User-delegated OAuth for the harness's Google-hosted Calendar connection."""

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import requests
from google.auth.credentials import TokenState
from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

CALENDAR_ENDPOINT = "https://calendarmcp.googleapis.com/mcp/v1self"
TOKEN_URI = "https://oauth2.googleapis.com/token"
SCOPES = (
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/calendar.events.readonly",
    "https://www.googleapis.com/auth/calendar.events.freebusy",
)
REAUTHORIZE = "Google Calendar authorization is invalid or revoked. Run python -m scripts.google_auth again."


class CalendarError(RuntimeError):
    """Only user-safe messages belong in this exception."""


def read_client(path: Path) -> dict[str, str]:
    try:
        client = json.loads(path.read_text(encoding="utf-8"))["installed"]
        if not all(isinstance(client[k], str) and client[k].strip() for k in ("client_id", "client_secret")):
            raise ValueError
    except (OSError, KeyError, TypeError, ValueError):
        raise CalendarError("Check HARNESS_GOOGLE_CLIENT_FILE. Use a Google Desktop OAuth JSON file.") from None
    # Keep both targets fixed, even when loading a downloaded client configuration.
    return {
        "client_id": client["client_id"],
        "client_secret": client["client_secret"],
        "auth_uri": "https://accounts.google.com/o/oauth2/v2/auth",
        "token_uri": TOKEN_URI,
    }


def check_scopes(granted) -> None:
    if isinstance(granted, str):
        granted = granted.split()
    if not granted or set(granted) != set(SCOPES):
        raise CalendarError("Google granted unexpected permissions. Reauthorize with the read-only LitKit client.")


async def verified_identity(token: str) -> tuple[str, str]:
    """Resolve the actual Google account over authenticated HTTPS, outside the LLM."""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(
                "https://openidconnect.googleapis.com/v1/userinfo",
                headers={"Authorization": f"Bearer {token}"},
            )
            response.raise_for_status()
            info = response.json()
            subject, email = info["sub"], info["email"]
            if not isinstance(subject, str) or not subject or info["email_verified"] is not True:
                raise ValueError
            if not isinstance(email, str) or "@" not in email:
                raise ValueError
            return subject, email
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        raise CalendarError("Unable to verify the Google account. Check connectivity and email consent.") from None


def _load_credentials(client_path: Path, token_path: Path) -> tuple[Credentials, str]:
    client = read_client(client_path)
    try:
        data = json.loads(token_path.read_text(encoding="utf-8"))
        if data["client_id"] != client["client_id"]:
            raise ValueError
        if not all(isinstance(data[k], str) and data[k] for k in ("refresh_token", "sub")):
            raise ValueError
        check_scopes(data["scopes"])
    except (OSError, KeyError, TypeError, ValueError):
        raise CalendarError(REAUTHORIZE) from None
    return Credentials(
        None, refresh_token=data["refresh_token"], token_uri=TOKEN_URI,
        client_id=client["client_id"], client_secret=client["client_secret"], scopes=SCOPES,
    ), data["sub"]


def _refresh(credentials: Credentials) -> Credentials:
    # Refresh a copy so a cancelled worker cannot publish an unchecked token.
    refreshed = credentials.with_token_uri(TOKEN_URI)
    try:
        with requests.Session() as session:
            request = Request(session=session)
            refreshed.refresh(lambda **kwargs: request(**{**kwargs, "timeout": 10, "allow_redirects": False}))
    except RefreshError as error:
        if "invalid_grant" in str(error) or "invalid_client" in str(error):
            raise CalendarError(REAUTHORIZE) from None
        raise CalendarError("Google Calendar token refresh failed. Check OAuth settings and network.") from None
    except Exception:
        raise CalendarError("Google Calendar token refresh failed. Check network connectivity.") from None
    if refreshed.granted_scopes is not None:
        check_scopes(refreshed.granted_scopes)
    if not isinstance(refreshed.token, str) or not refreshed.token or refreshed.expiry is None:
        raise CalendarError(REAUTHORIZE)
    return refreshed


class GoogleOAuthProvider(httpx.Auth):
    """One credential cache per harness. Never send bearer credentials to a different URL."""

    def __init__(self, credentials: Credentials, owner_email: str) -> None:
        self._credentials: Credentials | None = credentials
        self.owner_email = owner_email
        self._lock = asyncio.Lock()

    @classmethod
    async def connect(cls, client_path: Path, token_path: Path) -> "GoogleOAuthProvider":
        credentials, subject = await asyncio.to_thread(_load_credentials, client_path, token_path)
        credentials = await asyncio.to_thread(_refresh, credentials)
        actual, email = await verified_identity(credentials.token)
        if actual != subject:
            raise CalendarError(REAUTHORIZE)
        return cls(credentials, email)

    async def _current(self, rejected: Credentials | None = None) -> Credentials:
        async with self._lock:
            if self._credentials is None:
                raise CalendarError("Google Calendar authorization is closed.")
            if self._credentials is rejected or self._credentials.token_state != TokenState.FRESH:
                self._credentials = await asyncio.to_thread(_refresh, self._credentials)
            return self._credentials

    async def aclose(self) -> None:
        async with self._lock:
            self._credentials = None
            self.owner_email = ""

    async def async_auth_flow(self, request: httpx.Request) -> AsyncIterator[httpx.Request]:
        if request.url != httpx.URL(CALENDAR_ENDPOINT):
            raise CalendarError("Unexpected Google Calendar endpoint.")
        credentials = await self._current()
        credentials.apply(request.headers)
        response = yield request
        if response.status_code == 401:
            await response.aread()
            credentials = await self._current(rejected=credentials)
            credentials.apply(request.headers)
            response = yield request
            if response.status_code == 401:
                await response.aclose()
                raise CalendarError(REAUTHORIZE)
