import asyncio
import logging

from app.bootstrap import open_routing_clients
from app.config import RoutingSettings
from app.context.models.context import RoutingContext, TaskType
from app.context.router import RequestRouter
from app.llm.structured_router import StructuredRequestRouter
from app.telegram.app import create_application
from app.telegram.service import TelegramBotService

logger = logging.getLogger(__name__)


class RoutingResponder:
    def __init__(self, router: RequestRouter) -> None:
        self._router = router

    async def respond(self, *, user_id: str, conversation_id: str, text: str) -> str:
        plan = await self._router.route(RoutingContext(current_request=text))
        if plan is None:
            return "Routing decision: needs clarification"
        sources = ", ".join(source.value for source in plan.sources) or "none"
        return f"Route: {plan.task_type.value}\nContext hints: {sources}"


async def run_routing_harness(settings: RoutingSettings) -> None:
    if settings.telegram_owner_user_id is None:
        raise ValueError("Set TELEGRAM_OWNER_USER_ID to use the Telegram routing harness.")

    async with open_routing_clients(settings) as (model, classifier):
        router = StructuredRequestRouter(
            model,
            classifier,
            registered_tasks=tuple(TaskType),
            min_confidence=settings.laya_min_confidence,
        )
        probe = RoutingContext(current_request="Hello, how are you?")
        try:
            await classifier.classify(probe)
        except Exception as error:
            logger.warning("Laya startup check failed (%s). Routing can fall back to LiteLLM.", type(error).__name__)
        else:
            logger.info("Laya startup check passed")

        try:
            await router.route_llm(probe)
        except Exception as error:
            logger.warning("LiteLLM startup check failed (%s). Laya routing remains available.", type(error).__name__)
        else:
            logger.info("LiteLLM startup check passed")

        application = create_application(
            token=settings.telegram_bot_token.get_secret_value(),
            assistant=RoutingResponder(router),
            owner_user_id=settings.telegram_owner_user_id,
        )
        telegram = TelegramBotService(
            application=application,
            drop_pending_updates=settings.telegram_drop_pending_updates,
        )
        try:
            await telegram.start()
            await asyncio.Event().wait()
        finally:
            await telegram.stop()
