import argparse
import subprocess
from collections.abc import Sequence

from app.config import get_settings


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Check LitKit's Google Calendar configuration.")
    parser.add_argument("--warmup-mcp", action="store_true")
    args = parser.parse_args(argv)

    settings = get_settings()
    credentials = settings.google_oauth_credentials.resolve()
    token = settings.google_calendar_mcp_token_path.resolve()

    if not credentials.is_file():
        raise SystemExit(
            f"Google OAuth credentials file not found: {credentials}"
        )

    if not token.is_file() or token.stat().st_size == 0:
        raise SystemExit(
            "Google Calendar token is missing or empty. "
            "Run the MCP authentication flow first."
        )

    print("Google Calendar credentials: ready")
    if args.warmup_mcp:
        try:
            subprocess.run(
                [settings.calendar_mcp_executable, "--yes", settings.calendar_mcp_package, "--version"],
                check=True,
            )
        except FileNotFoundError as error:
            raise SystemExit(
                f"Calendar MCP executable not found: {settings.calendar_mcp_executable}"
            ) from error
        except subprocess.CalledProcessError as error:
            raise SystemExit(f"Calendar MCP warmup failed with exit code {error.returncode}.") from error


if __name__ == "__main__":
    main()
