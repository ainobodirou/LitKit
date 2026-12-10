from __future__ import annotations

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from fastapi import FastAPI
from starlette.types import Lifespan

if TYPE_CHECKING:
    from app.assistant.graph.nodes import OutcomeEvaluator
    from app.config import Settings

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | %(levelname)s |"
        "%(name)s | %(message)s"
    ),
)

async def health() -> dict[str, str]:
    return {"status": "ok"}


def _create_app(*, lifespan: Lifespan[FastAPI] | None = None) -> FastAPI:
    application = FastAPI(title="LitKit", version="0.1.0", lifespan=lifespan)
    application.add_api_route("/health", health, methods=["GET"])
    return application


def create_telegram_app(settings: Settings, *, evaluator: OutcomeEvaluator) -> FastAPI:
    from app.bootstrap import create_runtime
    from app.telegram.app import create_application
    from app.telegram.service import TelegramBotService

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        async with create_runtime(settings, evaluator=evaluator) as assistant:
            application = create_application(
                token=settings.telegram_bot_token.get_secret_value(),
                assistant=assistant,
                owner_user_id=settings.telegram_owner_user_id,
            )
            telegram = TelegramBotService(application=application)
            try:
                await telegram.start()
                yield
            finally:
                await telegram.stop()

    return _create_app(lifespan=lifespan)


app = _create_app()
