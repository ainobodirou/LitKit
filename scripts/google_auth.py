"""Authorize on a desktop or verify the mounted credentials in a headless container."""

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from google_auth_oauthlib.flow import InstalledAppFlow
from pydantic import ValidationError

from app.config import HarnessCalendarSettings
from app.mcp.google_oauth import (
    SCOPES,
    CalendarError,
    check_scopes,
    read_client,
    verified_identity,
)


def authorize(client_path: Path, token_path: Path) -> None:
    client = read_client(client_path)
    flow = InstalledAppFlow.from_client_config(
        {"installed": client}, scopes=SCOPES, autogenerate_code_verifier=True,
    )
    try:
        credentials = flow.run_local_server(
            host="127.0.0.1", port=0, access_type="offline", prompt="consent",
            timeout_seconds=300, authorization_prompt_message="Complete Google consent in your browser.",
        )
    except Exception:
        raise CalendarError("Google authorization failed. Check your Desktop client and consent settings.") from None
    finally:
        flow.oauth2session.close()
    if not credentials.refresh_token:
        raise CalendarError("Google did not issue offline access. Grant consent again.")
    check_scopes(credentials.granted_scopes)
    subject, _ = asyncio.run(verified_identity(credentials.token))
    token_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Write atomically with owner-only permissions. Never persist access or ID tokens.
    with NamedTemporaryFile(dir=token_path.parent, mode="w", delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump({
                "client_id": client["client_id"], "sub": subject,
                "refresh_token": credentials.refresh_token, "scopes": SCOPES,
            }, out)
            out.close()
            os.replace(temporary, token_path)
        finally:
            temporary.unlink(missing_ok=True)
    print("Google Calendar authorization saved. Recreate the harness after replacing secrets.")


async def check(settings: HarnessCalendarSettings, *, read: bool) -> None:
    from app.mcp.client import open_google_calendar

    logging.getLogger("mcp").setLevel(logging.CRITICAL)
    async with open_google_calendar(settings) as calendar:
        if calendar is None:
            raise CalendarError("Google Calendar is disabled.")
        print("Google Calendar authentication and tool discovery passed.")
        if read:
            async with calendar.open_tools() as tools:
                events = next(tool for tool in tools if tool.name == "list_events")
                await events.ainvoke({})
            print("Primary calendar read passed. No event data printed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check authentication and tool discovery only")
    mode.add_argument("--check-read", action="store_true", help="Also read the primary calendar once")
    args = parser.parse_args()
    try:
        settings = HarnessCalendarSettings()
        if not settings.harness_google_client_file or not settings.harness_google_token_file:
            raise CalendarError("Set HARNESS_GOOGLE_CLIENT_FILE and HARNESS_GOOGLE_TOKEN_FILE first.")
        if args.check or args.check_read:
            asyncio.run(check(settings, read=args.check_read))
        else:
            authorize(settings.harness_google_client_file, settings.harness_google_token_file)
    except (CalendarError, ValidationError) as error:
        raise SystemExit(str(error)) from None
    except OSError:
        raise SystemExit("Unable to write the Google token file. Check its location and permissions.") from None


if __name__ == "__main__":
    main()
