from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI
from starlette.types import Lifespan

if TYPE_CHECKING:
    from app.config import Settings


async def health() -> dict[str, str]:
    return {"status": "ok"}


def _create_app(*, lifespan: Lifespan[FastAPI] | None = None) -> FastAPI:
    application = FastAPI(title="LitKit", version="0.1.0", lifespan=lifespan)
    application.add_api_route("/health", health, methods=["GET"])
    return application


def create_telegram_app(settings: Settings) -> FastAPI:
    from app.bootstrap import create_runtime
    from app.telegram.app import create_tg_app
    from app.telegram.service import TelegramBotService

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        async with create_runtime(settings) as assistant:
            application = create_tg_app(
                token=settings.telegram_bot_token.get_secret_value(),
                assistant=assistant,
                owner_user_id=settings.telegram_owner_user_id,
            )
            telegram = TelegramBotService(
                application=application,
                drop_pending_updates=settings.telegram_drop_pending_updates,
            )
            try:
                await telegram.start()
                yield
            finally:
                await telegram.stop()

    return _create_app(lifespan=lifespan)


app = _create_app()


def main() -> None:
    import asyncio
    import json
    from logging.config import dictConfig
    from pathlib import Path

    from pydantic import ValidationError

    from app.config import RoutingSettings
    from app.mcp.google_oauth import CalendarError
    from app.routing_harness import run_routing_harness

    dictConfig(json.loads(Path(__file__).with_name("logging.json").read_text(encoding="utf-8")))
    try:
        settings = RoutingSettings()
    except ValidationError as error:
        raise SystemExit(str(error)) from None
    if settings.telegram_owner_user_id is None:
        raise SystemExit("Set TELEGRAM_OWNER_USER_ID to use the Telegram routing harness.")

    try:
        asyncio.run(run_routing_harness(settings))
    except CalendarError as error:
        raise SystemExit(str(error)) from None
    except KeyboardInterrupt:
        logging.getLogger(__name__).info("Routing harness stopped")


if __name__ == "__main__":
    main()
