from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial

from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from app.assistant.childfactory import ChildFactory
from app.assistant.models.graph import TaskConfiguration
from app.assistant.graph.nodes import OrchestrationNodes, OutcomeEvaluator
from app.assistant.graph.workflow import build_orchestrator_graph
from app.assistant.prompts import CALENDAR_PROMPT, FALLBACK_PROMPT
from app.assistant.AssistantService import AssistantService

from app.telegram.service import TelegramBotService
from app.telegram.app import create_application

from app.config import Settings
from app.llm.embeddings import TextEmbeddingService
from app.llm.litellm_client import LiteLLMClient
from app.llm.structured_router import StructuredRequestRouter
from app.mcp.client import create_mcp_client, open_mcp_tools
from app.mcp.tools import CALENDAR_TOOLS

from app.context.models.context import TaskType
from app.context.resolver import ContextResolver
from app.context.policies import policies_for_tasks

from app.storage.duckdb.db import DuckDBDatabase
from app.storage.duckdb.memories import DuckDBMemoryRepo

## bootstrap: creates runtime class that build all dependancies
## for assistant runtime

@dataclass(frozen = True)
class Runtime:
    assistant_service: AssistantService
    telegram_transport: TelegramBotService
    database: DuckDBDatabase
    orchestration_nodes: OrchestrationNodes
    litellm_client: LiteLLMClient
    # Create model clients, assistant service, telegram application and transport

    async def close(self) -> None:
        try:
            await self.telegram_transport.stop()
        finally:
            try:
                await self.litellm_client.aclose()
            finally:
                self.database.close()


def create_runtime(settings: Settings, *, evaluator: OutcomeEvaluator) -> Runtime:

    mcp_client = create_mcp_client(settings)
    litellm_client = LiteLLMClient(settings)
    model = ChatOpenAI(
        base_url=settings.litellm_base_url,
        api_key=settings.litellm_api_key.get_secret_value(),
        http_async_client=litellm_client,
        model="orchestrator",
        temperature=settings.assistant_temp,
        timeout=litellm_client.timeout,
        max_retries=0,
        use_responses_api=False,
    )

    @asynccontextmanager
    async def open_chat_tools() -> AsyncIterator[Sequence[BaseTool]]:
        yield []

    task_registry = {
        TaskType.CALENDAR: TaskConfiguration(
            model=model,
            child_alias="child",
            review_alias="orchestrator",
            distiller_alias="distiller",
            child_temperature=settings.specialist_temp,
            distiller_temperature=settings.specialist_temp,
            system_prompt=CALENDAR_PROMPT,
            open_tools=partial(
                open_mcp_tools, mcp_client, "calendar", approved_tool_ids=CALENDAR_TOOLS
            ),
            approved_tool_ids=CALENDAR_TOOLS,
        ),
        TaskType.GENERAL_CHAT: TaskConfiguration(
            model=model,
            child_alias="child",
            review_alias="orchestrator",
            distiller_alias="distiller",
            child_temperature=settings.assistant_temp,
            distiller_temperature=settings.specialist_temp,
            system_prompt=FALLBACK_PROMPT,
            open_tools=open_chat_tools,
            approved_tool_ids=(),
        ),
    }
    policies = policies_for_tasks(task_registry.keys())
    router = StructuredRequestRouter(model, registered_tasks=task_registry.keys())
    orchestration_nodes = OrchestrationNodes(child_factory=ChildFactory())
    orchestrator = build_orchestrator_graph(orchestration_nodes, evaluator=evaluator)

    embedding_service = TextEmbeddingService()
    database = DuckDBDatabase(path=settings.db_path)
    memory_repo = DuckDBMemoryRepo(conn=database.conn)
    context_resolver = ContextResolver(
        router=router,
        embedding_service=embedding_service,
        policies=policies,
        memory_repo=memory_repo,
    )
    assistant_service = AssistantService(
        context_resolver=context_resolver,
        orchestrator=orchestrator,
        task_registry=task_registry,
    )

    telegram_app = create_application(
        token = settings.telegram_bot_token.get_secret_value(),
        assistant = assistant_service,
        owner_user_id = settings.telegram_owner_user_id,
    )

    telegram_transport = TelegramBotService(
        application=telegram_app
    )

    return Runtime(
        assistant_service=assistant_service,
        telegram_transport=telegram_transport,
        database=database,
        orchestration_nodes=orchestration_nodes,
        litellm_client=litellm_client,
    )


