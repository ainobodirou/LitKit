from collections.abc import AsyncGenerator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from httpx import AsyncClient
from dataclasses import replace
from functools import partial

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from app.assistant.AssistantService import AssistantService
from app.assistant.childfactory import ChildFactory
from app.assistant.graph.nodes import OrchestrationNodes, OutcomeEvaluator
from app.assistant.graph.workflow import build_orchestrator_graph
from app.assistant.models.graph import TaskConfiguration
from app.assistant.prompts import CALENDAR_PROMPT, FALLBACK_PROMPT
from app.config import RoutingSettings, Settings
from app.context.models.context import TaskType
from app.context.policies import policies_for_tasks
from app.context.resolver import ContextResolver
from app.llm.embeddings import TextEmbeddingService
from app.llm.litellm_client import LiteLLMClient
from app.llm.laya_classifier import LayaClassifier
from app.llm.structured_router import StructuredRequestRouter
from app.mcp.client import create_mcp_client, open_mcp_tools
from app.mcp.tools import CALENDAR_TOOLS
from app.storage.duckdb.db import DuckDBDatabase
from app.storage.duckdb.memories import DuckDBMemoryRepo


@asynccontextmanager
async def open_routing_clients(
    settings: RoutingSettings,
) -> AsyncGenerator[tuple[BaseChatModel, LayaClassifier], None]:
    async with (
        LiteLLMClient(settings) as litellm,
        AsyncClient(base_url=settings.laya_base_url, timeout=settings.laya_timeout) as laya,
    ):
        yield _build_model(settings, litellm), LayaClassifier(laya)


@asynccontextmanager
async def create_runtime(settings: Settings, *, evaluator: OutcomeEvaluator) -> AsyncGenerator[AssistantService, None]:
    async with AsyncExitStack() as resources:
        model, classifier = await resources.enter_async_context(open_routing_clients(settings))
        registry = _build_task_registry(settings, model)
        policies = policies_for_tasks(registry.keys(), max_memories=settings.context_max_memories)

        router = StructuredRequestRouter(model = model,
                request_classifier=classifier,
                registered_tasks=registry.keys(),
                min_confidence=settings.laya_min_confidence)
        
        database = DuckDBDatabase(path=settings.db_path)
        resources.callback(database.close)

        resolver = ContextResolver(
            router=router,
            policies=policies,
            embedding_service=TextEmbeddingService(model_name=settings.embedding_model),
            memory_repo=DuckDBMemoryRepo(conn=database.conn),
        )
        orchestrator = build_orchestrator_graph(
            OrchestrationNodes(
                child_factory=ChildFactory(),
                soft_token_budget=settings.context_soft_token_budget,
            ),
            evaluator=evaluator,
        )
        yield AssistantService(
            context_resolver=resolver,
            orchestrator=orchestrator,
            task_registry=registry,
            max_attempts=settings.workflow_max_attempts,
        )


def _build_model(settings: RoutingSettings, litellm: LiteLLMClient) -> BaseChatModel:
    return ChatOpenAI(
        base_url=settings.litellm_base_url,
        api_key=settings.litellm_api_key.get_secret_value(),
        http_async_client=litellm,
        model="orchestrator",
        temperature=settings.assistant_temp,
        timeout=litellm.timeout,
        max_retries=settings.litellm_max_retries,
        use_responses_api=False,
    )


@asynccontextmanager
async def _open_no_tools() -> AsyncGenerator[Sequence[BaseTool], None]:
    yield ()


def _build_task_registry(
    settings: Settings,
    model: BaseChatModel,
) -> dict[TaskType, TaskConfiguration]:
    calendar_client = create_mcp_client(settings)

    chat = TaskConfiguration(
        model=model,
        child_alias="child",
        review_alias="orchestrator",
        distiller_alias="distiller",
        child_temperature=settings.assistant_temp,
        distiller_temperature=settings.specialist_temp,
        system_prompt=FALLBACK_PROMPT,
        open_tools=_open_no_tools,
        approved_tool_ids=(),
    )
    calendar = replace(
        chat,
        child_temperature=settings.specialist_temp,
        system_prompt=CALENDAR_PROMPT,
        open_tools=partial(
            open_mcp_tools,
            calendar_client,
            "calendar",
            approved_tool_ids=CALENDAR_TOOLS,
        ),
        approved_tool_ids=CALENDAR_TOOLS,
    )
    return {
        TaskType.GENERAL_CHAT: chat,
        TaskType.CALENDAR: calendar,
    }
