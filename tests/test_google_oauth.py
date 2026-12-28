import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import parse_qs

import httpx
import pytest
import requests
from pydantic import ValidationError

from app.config import HarnessCalendarSettings, Settings
from app.mcp import google_oauth as oauth
from app.mcp.google_oauth import CALENDAR_ENDPOINT, SCOPES, CalendarError, GoogleOAuthProvider
from scripts import google_auth


@pytest.fixture
def files(tmp_path):
    client, token = tmp_path / "client.json", tmp_path / "token.json"
    client.write_text(json.dumps({"installed": {
        "client_id": "desktop", "client_secret": "local-secret", "token_uri": "https://invalid.test",
    }}))
    token.write_text(json.dumps({
        "client_id": "desktop", "sub": "account", "refresh_token": "refresh-secret", "scopes": SCOPES,
    }))
    return client, token


@pytest.fixture
def tokens(monkeypatch):
    state = SimpleNamespace(count=0, status=200, response={}, identity=("account", "private@example.test"))

    def refresh(session, method, url, data, **kwargs):
        assert method == "POST" and url == oauth.TOKEN_URI
        assert kwargs["timeout"] == 10 and kwargs["allow_redirects"] is False
        body = parse_qs(data.decode())
        assert body["refresh_token"] == ["refresh-secret"]
        assert body["client_secret"] == ["local-secret"]
        assert set(body["scope"][0].split()) == set(SCOPES)
        state.count += 1
        response = requests.Response()
        response.status_code = state.status
        response._content = json.dumps(state.response or {
            "access_token": f"short-{state.count}", "expires_in": 3600, "scope": " ".join(SCOPES),
        }).encode()
        return response

    async def verify(token):
        assert token == "short-1"
        return state.identity

    monkeypatch.setattr(requests.Session, "request", refresh)
    monkeypatch.setattr(oauth, "verified_identity", verify)
    return state


@pytest.mark.asyncio
async def test_refresh_cached_serialized_and_never_sent_elsewhere(files, tokens):
    original = files[1].read_bytes()
    auth = await GoogleOAuthProvider.connect(*files)
    assert auth.owner_email == "private@example.test"
    seen = []

    def serve(request):
        seen.append(request.headers["Authorization"])
        return httpx.Response(200)

    async with httpx.AsyncClient(auth=auth, transport=httpx.MockTransport(serve)) as client:
        await client.post(CALENDAR_ENDPOINT)
        assert tokens.count == 1
        auth._credentials.expiry = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(seconds=10)
        await asyncio.gather(*(client.post(CALENDAR_ENDPOINT) for _ in range(10)))
        assert tokens.count == 2
        assert seen == ["Bearer short-1"] + ["Bearer short-2"] * 10
        with pytest.raises(CalendarError, match="endpoint"):
            await client.get("https://other.example.test/mcp")
        await auth.aclose()
        with pytest.raises(CalendarError, match="closed"):
            await client.post(CALENDAR_ENDPOINT)
    assert files[1].read_bytes() == original


@pytest.mark.asyncio
@pytest.mark.parametrize("final_status", [200, 401])
async def test_unauthorized_retries_exactly_once(files, tokens, final_status):
    auth = await GoogleOAuthProvider.connect(*files)
    calls = []

    def serve(request):
        calls.append((request.headers["Authorization"], request.content))
        return httpx.Response(401 if len(calls) == 1 else final_status)

    async with httpx.AsyncClient(auth=auth, transport=httpx.MockTransport(serve)) as client:
        if final_status == 401:
            with pytest.raises(CalendarError, match="google_auth"):
                await client.post(CALENDAR_ENDPOINT, content=b"read")
        else:
            assert (await client.post(CALENDAR_ENDPOINT, content=b"read")).status_code == 200
    assert calls == [("Bearer short-1", b"read"), ("Bearer short-2", b"read")]
    assert tokens.count == 2


@pytest.mark.asyncio
async def test_invalid_grant_scope_and_account_fail_closed(files, tokens, caplog):
    tokens.status = 400
    tokens.response = {"error": "invalid_grant", "error_description": "refresh-secret"}
    with pytest.raises(CalendarError, match="google_auth") as error:
        await GoogleOAuthProvider.connect(*files)
    assert "refresh-secret" not in str(error.value) + caplog.text
    tokens.status = 200
    tokens.response = {"access_token": "bad", "expires_in": 3600, "scope": " ".join((*SCOPES, "write"))}
    with pytest.raises(CalendarError, match="permissions"):
        await GoogleOAuthProvider.connect(*files)
    tokens.count, tokens.response, tokens.identity = 0, {}, ("different", "other@example.test")
    with pytest.raises(CalendarError, match="google_auth"):
        await GoogleOAuthProvider.connect(*files)


@pytest.mark.asyncio
@pytest.mark.parametrize(("which", "data"), [
    (0, "not json"), (0, '{"web":{}}'), (1, "null"), (1, '{"client_id":"wrong"}'),
    (1, '{"client_id":"desktop","refresh_token":"","sub":"abc"}'),
])
async def test_malformed_files_never_attempt_refresh(files, tokens, which, data):
    files[which].write_text(data)
    with pytest.raises(CalendarError):
        await GoogleOAuthProvider.connect(*files)
    assert tokens.count == 0


def test_harness_settings_optional_pair_and_independent_full_runtime(files, monkeypatch):
    monkeypatch.setenv("HARNESS_GOOGLE_CLIENT_FILE", "")
    monkeypatch.setenv("HARNESS_GOOGLE_TOKEN_FILE", " ")
    assert HarnessCalendarSettings(_env_file=None).harness_google_client_file is None
    monkeypatch.setenv("HARNESS_GOOGLE_TOKEN_FILE", str(files[1]))
    with pytest.raises(ValidationError, match="Set both"):
        HarnessCalendarSettings(_env_file=None)
    full = Settings(
        _env_file=None, litellm_base_url="https://test", litellm_api_key="test", telegram_bot_token="test",
        google_oauth_credentials="legacy", google_calendar_mcp_token_path="legacy-token",
    )
    assert str(full.google_oauth_credentials) == "legacy"
    monkeypatch.setenv("HARNESS_GOOGLE_CLIENT_FILE", str(files[1]))
    with pytest.raises(ValidationError, match="separate"):
        HarnessCalendarSettings(_env_file=None)
    monkeypatch.setenv("HARNESS_GOOGLE_CLIENT_FILE", str(files[0]))
    with pytest.raises(ValidationError, match="time zone"):
        HarnessCalendarSettings(_env_file=None, calendar_timezone="Imaginary/Zone")


def test_desktop_authorization_stores_only_refresh_credentials(files, monkeypatch, capsys):
    credentials = SimpleNamespace(refresh_token="new-refresh", granted_scopes=SCOPES, token="ephemeral")
    flow = Mock()
    flow.run_local_server.return_value = credentials
    create = Mock(return_value=flow)
    monkeypatch.setattr(google_auth.InstalledAppFlow, "from_client_config", create)
    monkeypatch.setattr(google_auth, "verified_identity", AsyncMock(return_value=("account", "owner@test")))
    google_auth.authorize(*files)
    assert create.call_args.kwargs == {"scopes": SCOPES, "autogenerate_code_verifier": True}
    args = flow.run_local_server.call_args.kwargs
    assert args["host"] == "127.0.0.1" and args["port"] == 0 and args["access_type"] == "offline"
    assert files[1].stat().st_mode & 0o777 == 0o600
    assert json.loads(files[1].read_text()) == {
        "client_id": "desktop", "sub": "account", "refresh_token": "new-refresh", "scopes": list(SCOPES),
    }
    assert "new-refresh" not in capsys.readouterr().out
    credentials.refresh_token = None
    with pytest.raises(CalendarError, match="offline"):
        google_auth.authorize(*files)
    assert json.loads(files[1].read_text())["refresh_token"] == "new-refresh"


@pytest.mark.asyncio
@pytest.mark.parametrize("verified", [True, False, "true", None])
async def test_userinfo_requires_verified_address_and_does_not_follow_redirects(monkeypatch, verified):
    def respond(request):
        assert request.url == "https://openidconnect.googleapis.com/v1/userinfo"
        assert request.headers["Authorization"] == "Bearer temporary"
        return httpx.Response(200, json={
            "email_verified": verified, "sub": "account", "email": "owner@example.test",
        })

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    assert not client.follow_redirects
    monkeypatch.setattr(oauth.httpx, "AsyncClient", Mock(return_value=client))
    if verified is True:
        assert await oauth.verified_identity("temporary") == ("account", "owner@example.test")
    else:
        with pytest.raises(CalendarError, match="verify") as error:
            await oauth.verified_identity("temporary")
        assert "owner@example.test" not in str(error.value)
    assert client.is_closed


def test_installed_app_can_generate_offline_pkce_consent_url(files):
    from urllib.parse import urlparse

    flow = google_auth.InstalledAppFlow.from_client_config(
        {"installed": oauth.read_client(files[0])}, scopes=SCOPES, autogenerate_code_verifier=True,
    )
    try:
        flow.redirect_uri = "http://127.0.0.1:12345/"
        url, state = flow.authorization_url(access_type="offline", prompt="consent")
        params = parse_qs(urlparse(url).query)
        assert state and params["code_challenge_method"] == ["S256"]
        assert params["access_type"] == ["offline"] and params["redirect_uri"] == [flow.redirect_uri]
        assert set(params["scope"][0].split()) == set(SCOPES)
    finally:
        flow.oauth2session.close()
