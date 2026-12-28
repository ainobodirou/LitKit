import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime

from app.assistant.assistant import AssistantService
from app.assistant.prompts import HOSTED_CALENDAR_PROMPT
from app.bootstrap import build_orchestrator, build_routing, open_routing_clients
from app.config import RoutingSettings
from app.context.models.context import RoutingContext, TaskType
from app.context.policies import policies_for_tasks
from app.context.resolver import ContextResolver
from app.llm.harness_evaluator import HarnessEvaluator
from app.mcp.client import open_google_calendar
from app.mcp.google_calendar import GOOGLE_READ_TOOLS
from app.telegram.app import create_tg_app
from app.telegram.service import TelegramBotService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def open_ephemeral_runtime(settings: RoutingSettings) -> AsyncIterator[AssistantService]:
    """Share the clients and compiled graph, with fresh state for each request."""
    if settings.harness_google_client_file and settings.telegram_owner_user_id is None:
        raise ValueError("Set TELEGRAM_OWNER_USER_ID before enabling Calendar.")
    async with (
        open_google_calendar(settings) as calendar,
        open_routing_clients(settings) as (model, classifier),
    ):
        router, registry = build_routing(settings, model, classifier, calendar_client=None)
        logger.info(
            "Laya routing configured: min_confidence=%.3f registered_tasks=%s",
            settings.laya_min_confidence,
            ",".join(task.value for task in registry),
        )
        if calendar is not None:
            zone = calendar.zone
            registry[TaskType.CALENDAR] = replace(
                registry[TaskType.CALENDAR],
                private_owner_id=str(settings.telegram_owner_user_id),
                system_prompt=lambda: HOSTED_CALENDAR_PROMPT.format(
                    now=datetime.now(zone).isoformat(timespec="minutes"), zone=zone.key,
                ),
                approved_tool_ids=GOOGLE_READ_TOOLS,
                open_tools=calendar.open_tools,
            )
            logger.info("Google Calendar read-only tools verified.")
        logger.info("Registered tasks: %s", ", ".join(task.value for task in registry))
        resolver = ContextResolver(
            router=router,
            policies=policies_for_tasks(registry.keys(), max_memories=0),
            embedding_service=None,
            memory_repo=None,
        )
        evaluator = HarnessEvaluator(model, calendar_zone=calendar.zone if calendar else None)
        assistant = AssistantService(
            context_resolver=resolver,
            orchestrator=build_orchestrator(settings, evaluator=evaluator),
            task_registry=registry,
            max_attempts=settings.workflow_max_attempts,
        )
        logger.info("Orchestrator graph compiled for ephemeral execution.")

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
            logger.warning(
                "LiteLLM startup check failed (%s). Generation and review require LiteLLM.",
                type(error).__name__,
            )
        else:
            logger.info("LiteLLM startup check passed")

        yield assistant


async def run_routing_harness(settings: RoutingSettings) -> None:
    if settings.telegram_owner_user_id is None:
        raise ValueError("Set TELEGRAM_OWNER_USER_ID to use the Telegram routing harness.")

    async with open_ephemeral_runtime(settings) as assistant:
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
            await asyncio.Event().wait()
        finally:
            await telegram.stop()
