# LitKit

LitKit is a modular, provider-agnostic personal assistant for everyday planning and tasks.

## Local checks

From the repository root, create a Python virtual environment and activate it.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.

Run the health endpoint at `http://127.0.0.1:8001/health`. The pytest suite and health endpoint require no service credentials.

```sh
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

## Ephemeral Telegram harness

Set `LITELLM_BASE_URL`, `LITELLM_API_KEY`, `TELEGRAM_BOT_TOKEN`, and `TELEGRAM_OWNER_USER_ID` in `.env`. Start Laya at `LAYA_BASE_URL` (defaults to `http://127.0.0.1:8000`). Run the harness from the repository root.

```sh
python -m app.main
```

The harness registers `general_chat` and `calendar` and compiles the orchestrator graph once per run. It probes Laya and LiteLLM before starting Telegram polling. Stop it with Ctrl+C.

Each message starts a fresh workflow. Laya routes it, with LiteLLM as the fallback. If routing needs clarification, the bot asks directly. Otherwise a child using `LITELLM_SPECIALIST_MODEL` drafts the reply. A separate call to `LITELLM_ORCHESTRATOR_MODEL` reviews every draft. The reviewer can accept it, request a revision, ask for clarification, or block the reply. `WORKFLOW_MAX_ATTEMPTS` defaults to 2, including the first draft. An invalid or unavailable review withholds the draft.

The harness keeps feedback only during the current request. It uses no database, saved history, embeddings, or graph checkpoints. Start it with `docker compose up -d --build`. Leave both `HARNESS_GOOGLE_*` file settings empty for calendar drafts and planning advice without live access.

For private, read-only access to your primary calendar and availability, follow the [Google Calendar setup and home-server deployment guide](docs/google-calendar-harness.md). Set both OAuth file paths in `.env` and use the same Compose command. The harness mounts both files read-only and stops before Telegram polling if the Google startup check fails. The full runtime continues to use its local Node.js MCP server.

## Inference and assistant settings

Copy `.env.example` to `.env`. Set `LITELLM_BASE_URL` to your existing gateway's OpenAI-compatible `/v1` URL and set `LITELLM_API_KEY` to its client key. If your gateway uses different model aliases, set `LITELLM_ORCHESTRATOR_MODEL`, `LITELLM_SPECIALIST_MODEL`, and `LITELLM_DISTILLER_MODEL` to one alias each. If you have active plural `*_MODELS` overrides, migrate the first alias from each list to its singular setting. The gateway handles model fallback. The connection check uses the orchestrator alias and needs only the gateway settings.

```sh
python -m tests.llm_connect
```

The assistant runtime also uses a separate Laya service, which defaults to `http://127.0.0.1:8000`, and loads the configured embedding model on startup. To run the Telegram app from Python, pass full `Settings` and an `OutcomeEvaluator` to `create_telegram_app`. For calendar workflows, install Node.js and set the Google OAuth credentials and token paths. All runtime settings and defaults are in `app/config.py`.

To check calendar credentials and prepare the configured MCP package, run `python -m scripts.preflight --warmup-mcp`. On Windows, `scripts/start.ps1` runs this preflight before starting the health endpoint. Use `-SkipMcpWarmup` to skip package warmup.
