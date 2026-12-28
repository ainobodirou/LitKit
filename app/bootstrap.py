from collections.abc import AsyncGenerator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from functools import partial

from httpx import AsyncClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.graph.state import CompiledStateGraph

from app.assistant.assistant import AssistantService
from app.assistant.childfactory import ChildFactory
from app.assistant.graph.nodes import OrchestrationNodes, OutcomeEvaluator
from app.assistant.graph.workflow import build_orchestrator_graph
from app.assistant.models.task_config import TaskConfiguration
from app.assistant.policies.calendar import CalendarPolicy
from app.assistant.policies.general_chat import GeneralChatPolicy
from app.assistant.prompts import (
    CALENDAR_PROMPT,
    FALLBACK_PROMPT,
    SYSTEM_PROMPT,
)
from app.config import AssistantSettings, Settings
from app.context.classifier import RequestClassifier
from app.context.models.context import TaskType
from app.context.policies import policies_for_tasks
from app.context.resolver import ContextResolver
from app.llm.embeddings import TextEmbeddingService
from app.llm.harness_evaluator import HarnessEvaluator
from app.llm.litellm_client import LiteLLMClient
from app.llm.laya_classifier import LayaClassifier
from app.llm.structured_router import StructuredRequestRouter
from app.llm.models import ModelRole
from app.mcp.client import create_mcp_client, open_mcp_tools
from app.mcp.tools import CALENDAR_TOOLS
from app.storage.duckdb.db import DuckDBDatabase
from app.storage.duckdb.memories import DuckDBMemoryRepo



@asynccontextmanager
async def open_routing_clients(
    settings: AssistantSettings,
) -> AsyncGenerator[tuple[BaseChatModel, LayaClassifier], None]:
    async with (
        LiteLLMClient(settings) as litellm,
        AsyncClient(
            base_url=settings.litellm_base_url,
            headers ={
                "Authorization": (
                f"Bearer {settings.litellm_api_key.get_secret_value()}"
                )
            },
            timeout=settings.laya_timeout) as laya,):
        yield _build_model(settings, litellm), LayaClassifier(laya)


@asynccontextmanager
async def create_runtime(settings: Settings) -> AsyncGenerator[AssistantService, None]:
    async with AsyncExitStack() as resources:
        model, classifier = await resources.enter_async_context(open_routing_clients(settings))
        evaluator = build_evaluator(settings, model)
        router, registry = build_routing(
            settings, model, classifier, calendar_client=create_mcp_client(settings)
        )
        policies = policies_for_tasks(registry.keys(), max_memories=settings.context_max_memories)

        database = DuckDBDatabase(path=settings.db_path)
        resources.callback(database.close)

        resolver = ContextResolver(
            router=router,
            policies=policies,
            embedding_service=TextEmbeddingService(model_name=settings.embedding_model),
            memory_repo=DuckDBMemoryRepo(conn=database.conn),
        )
        yield AssistantService(
            context_resolver=resolver,
            orchestrator=build_orchestrator(settings, evaluator=evaluator),
            task_registry=registry,
            max_attempts=settings.workflow_max_attempts,
        )


def build_evaluator(settings: AssistantSettings, model: BaseChatModel) -> OutcomeEvaluator:
    """Build the shared outcome reviewer used by the orchestration graph."""
    del settings
    return HarnessEvaluator(model)


def build_routing(
    settings: AssistantSettings,
    model: BaseChatModel,
    classifier: RequestClassifier,
    *,
    calendar_client: MultiServerMCPClient | None,
) -> tuple[StructuredRequestRouter, dict[TaskType, TaskConfiguration]]:
    registry = _build_task_registry(settings, model, calendar_client=calendar_client)
    router = StructuredRequestRouter(
        model=model,
        request_classifier=classifier,
        registered_tasks=registry.keys(),
        min_confidence=settings.laya_min_confidence,
    )
    return router, registry


def build_orchestrator(
    settings: AssistantSettings, *, evaluator: OutcomeEvaluator
) -> CompiledStateGraph:
    return build_orchestrator_graph(
        OrchestrationNodes(
            child_factory=ChildFactory(),
            soft_token_budget=settings.context_soft_token_budget,
        ),
        evaluator=evaluator,
    )


def _build_model(settings: AssistantSettings, litellm: LiteLLMClient) -> BaseChatModel:
    return ChatOpenAI(
        base_url=settings.litellm_base_url,
        api_key=settings.litellm_api_key.get_secret_value(),
        http_async_client=litellm,
        model=ModelRole.ORCHESTRATOR.value,
        #temperature=settings.assistant_temp,
        timeout=litellm.timeout,
        max_retries=settings.litellm_max_retries,
        use_responses_api=False,
    )


@asynccontextmanager
async def _open_no_tools() -> AsyncGenerator[Sequence[BaseTool], None]:
    yield ()


def _build_task_registry(
    settings: AssistantSettings,
    model: BaseChatModel,
    *,
    calendar_client: MultiServerMCPClient | None,
) -> dict[TaskType, TaskConfiguration]:
    chat = TaskConfiguration(
        model=model,
        child=ModelRole.SPECIALIST,
        reviewer=ModelRole.REVIEWER,
        distiller=ModelRole.DISTILLER,
        child_temperature=settings.assistant_temp,
        distiller_temperature=settings.specialist_temp,
        system_prompt=FALLBACK_PROMPT if calendar_client is not None else SYSTEM_PROMPT,
        open_tools=_open_no_tools,
        approved_tool_ids=(),
        workflow_policy=GeneralChatPolicy(),
    )
    if calendar_client is not None:
        calendar = replace(
            chat,
            child_temperature=settings.specialist_temp,
            system_prompt=CALENDAR_PROMPT,
            open_tools=partial(
                open_mcp_tools, calendar_client, "calendar", approved_tool_ids=CALENDAR_TOOLS
            ),
            approved_tool_ids=CALENDAR_TOOLS,
            workflow_policy=CalendarPolicy(),
            private_owner_id=str(settings.telegram_owner_user_id)

        )
        return {TaskType.GENERAL_CHAT: chat, TaskType.CALENDAR: calendar}
    return {TaskType.GENERAL_CHAT: chat}
