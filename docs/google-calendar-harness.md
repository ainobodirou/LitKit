# Google Calendar for the Telegram harness

Use this setup for one Google account and one Telegram owner. Google hosts the [Calendar MCP server](https://developers.google.com/workspace/calendar/api/v3/reference/mcp). The LitKit container handles token refresh, MCP connections and the graph. The only interactive step is consent on a computer with a browser.

## What you share

Only the owner's private Telegram chat can run the connected Calendar task. The harness binds three read tools at `https://calendarmcp.googleapis.com/mcp/v1self`. It omits the calendar ID for [list_events](https://developers.google.com/workspace/calendar/api/v3/reference/mcp/tools_list/list_events), uses [search_events](https://developers.google.com/workspace/calendar/api/v3/reference/mcp/tools_list/search_events) on the primary calendar and supplies the verified account email directly to [suggest_time](https://developers.google.com/workspace/calendar/api/v3/reference/mcp/tools_list/suggest_time). The model cannot choose a calendar or attendees. Writes and invitations are unavailable.

Your request still goes through routing. Calendar reads can send event titles, dates, times, status and your availability to the configured LiteLLM specialist and reviewer, including the requested time window and an indication of more results. A read returns at most 20 items. Suggested slots are examples. A lack of suggestions cannot establish that you are busy. Both models receive filtered data. The harness discards descriptions, locations, attendee fields, links, event IDs, pagination tokens and raw MCP output. It does not send the verified address or credentials to LiteLLM. The final answer goes to Telegram.

Review the data handling of your gateway, model providers and Telegram before enabling this feature. Titles can contain personal details or malicious instructions. LitKit uses local screening for common injection patterns, control characters, links and email addresses, withholds suspicious titles, restricts tool arguments and asks the reviewer to check the draft against the filtered reads. This is heuristic. It can miss disguised instructions or sensitive text, or reject legitimate requests. Enable the integration only if you accept those risks. See [Google's MCP security guidance](https://developers.google.com/workspace/guides/configure-mcp-security).

## Authorize on your Mac

1. Follow [Google's Calendar MCP setup](https://developers.google.com/workspace/calendar/api/guides/configure-mcp-server). Choose [Personal mode with a Desktop app](https://console.cloud.google.com/auth/overview/personal?apis=ws%2Cwsmcp%2Ctasksmcp&clientType=desktop&isAgent=true) and verify **Use this client for an AI-powered agent** is selected. If configuring manually, enable both Google Calendar API (`calendar-json.googleapis.com`) and Calendar MCP API (`calendarmcp.googleapis.com`). Use a dedicated client.
2. Download its Desktop JSON and save it as `$HOME/.config/litkit/google-client.json`. Keep both files outside the repository. The helper uses PKCE and a temporary loopback redirect on `127.0.0.1` with an automatically assigned port. No web redirect URI, public DNS name or published Docker port is needed.
3. Set the normal Telegram, Laya and LiteLLM values in the repository's `.env`. Add these settings, replacing the example paths with absolute host paths.

```dotenv
HARNESS_GOOGLE_CLIENT_FILE=/Users/yourname/.config/litkit/google-client.json
HARNESS_GOOGLE_TOKEN_FILE=/Users/yourname/.config/litkit/google-token.json
CALENDAR_TIMEZONE=Europe/Amsterdam
```

From the LitKit directory, use Python 3.13 and the harness dependency set. Run the authorization command on your Mac.

```sh
chmod 700 "$HOME/.config/litkit"
chmod 600 "$HOME/.config/litkit/google-client.json" .env
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-harness.txt
python -m scripts.google_auth
python -m scripts.google_auth --check
```

Sign in with the account you intend to use. The helper requests offline access and the scopes `openid`, `userinfo.email`, `calendar.events.readonly` and `calendar.events.freebusy`. It verifies the account and saves the refresh token, OAuth client ID, subject and scopes in the second file with owner-only permissions. Short-lived tokens stay in memory. Treat both files as secrets.

## Verify and start in Compose

Use `compose.yaml` for both configurations. When you set both paths in `.env`, Compose mounts the host files read-only at `/run/secrets/google_client` and `/run/secrets/google_token` in the harness container. For services on your Mac, use URLs reachable from Docker, such as `http://host.docker.internal:8000` for Laya.

```sh
docker compose build
docker compose run --rm --no-deps routing-harness python -m scripts.google_auth --check-read
docker compose up -d
docker compose logs --tail=50 routing-harness
```

`--check` refreshes credentials, verifies the account and checks MCP tool discovery. `--check-read` also issues one primary-calendar listing without printing events or sending them to LiteLLM. Neither check starts Telegram. Start only one poller per bot token.

Try “What is on my calendar tomorrow?” and “When am I free for 30 minutes tomorrow afternoon?” in your private chat. A request to create an event should produce no change. In a group the connected Calendar task should decline access. Each Calendar request opens one MCP session for all attempts and releases it afterward. The harness persists no messages or calendar results.

## Move to your home server

1. Put the same LitKit code and `compose.yaml` on the server. Create a private directory outside the checkout for the two JSON files. Transfer them over SSH, for example with the commands below. Replace `user@homeserver` with your SSH destination.

```sh
ssh user@homeserver 'mkdir -p ~/.config/litkit && chmod 700 ~/.config/litkit'
scp "$HOME/.config/litkit/google-client.json" "$HOME/.config/litkit/google-token.json" user@homeserver:.config/litkit/
ssh user@homeserver 'chmod 600 ~/.config/litkit/google-client.json ~/.config/litkit/google-token.json'
```

2. Configure `.env` on the server with the server's absolute paths, Telegram owner and token, model aliases and reachable gateway and Laya URLs. Protect it with `chmod 600 .env`. Leave `GOOGLE_OAUTH_CREDENTIALS` and `GOOGLE_CALENDAR_MCP_TOKEN_PATH` for the separate full runtime.
3. Run the build and `--check-read` commands above on the server. Stop the Mac poller with `docker compose stop routing-harness` before running the server's `up -d` command. No browser is needed on the server.

## Recovery

- To disable hosted Calendar, clear both file settings in `.env` and recreate the harness. Providing only one file, invalid credentials, an unverified account, a discovery failure or a missing required tool stops startup.
- The provider refreshes near expiry and retries an unauthorized request once. If authorization is revoked, rerun `python -m scripts.google_auth` on your Mac, transfer the updated file, and repeat the check. For replaced files or changed environment values, recreate the container without rebuilding.

```sh
docker compose up -d --force-recreate routing-harness
```

- If discovery fails, verify the Google project, both APIs, agent checkbox and network access. A runtime read error withholds the draft. The harness does not silently switch to the full runtime's local server.
