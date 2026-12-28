import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from functools import partial
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock, Mock

import httpx
import pytest
from langchain_core.messages import AIMessage
from telegram.ext import MessageHandler

from app import bootstrap
from app.assistant import childfactory
from app.assistant.childfactory import ChildFactory
from app.assistant.graph.nodes import RetrievalDecision
from app.assistant.models.task_config import TaskConfiguration
from app.assistant.policies.calendar import CalendarPolicy
from app.assistant.prompts import CALENDAR_PROMPT, FALLBACK_PROMPT
from app.assistant.state.orchestrator import EvaluationDecision
from app.assistant.state.subgraph import SubgraphState
from app.config import Settings
from app.context.models.context import ContextPlan, ContextSource, Memory, TaskType
from app.context.policies import TASK_POLICIES
from app.main import create_telegram_app
from app.mcp import client as mcp_client
from app.mcp.tools import CALENDAR_TOOLS
from app.llm.models import ModelRole
from app.storage.duckdb import db as duckdb_database
from app.telegram import app as telegram_app
from app.telegram.service import TelegramBotService


def test_child_factory_forwards_agent_configuration(monkeypatch):
    runnable = Mock()
    create_agent = Mock(return_value=runnable)
    monkeypatch.setattr(childfactory, "create_agent", create_agent)
    model = Mock()
    tools = [Mock()]
    configuration = TaskConfiguration(
        model=model,
        child=ModelRole.SPECIALIST,
        reviewer=ModelRole.REVIEWER,
        distiller=ModelRole.DISTILLER,
        child_temperature=0.3,
        distiller_temperature=0.3,
        system_prompt=CALENDAR_PROMPT,
        open_tools=Mock(),
        approved_tool_ids=("list-events",),
        workflow_policy=CalendarPolicy(),
    )

    result = ChildFactory().build(configuration, tools=tools)

    create_agent.assert_called_once_with(
        model=model,
        tools=tools,
        system_prompt=CALENDAR_PROMPT,
        state_schema=SubgraphState,
        middleware=[childfactory.include_feedback, ANY],
    )
    assert result is runnable


@pytest.fixture
def graph_runtime_dependencies(monkeypatch):
    events = []
    session = object()
    calendar_tools = [SimpleNamespace(name=name) for name in CALENDAR_TOOLS]
    unapproved_tool = SimpleNamespace(name="delete-calendar")

    @asynccontextmanager
    async def calendar_session():
        events.append("opened")
        try:
            yield session
        finally:
            events.append("closed")

    async def load_tools(active_session):
        assert active_session is session
        assert events == ["opened"]
        events.append("loaded")
        return [*calendar_tools, unapproved_tool]

    open_session = Mock(side_effect=lambda name: calendar_session())
    load_mcp_tools = AsyncMock(side_effect=load_tools)
    model = Mock(ainvoke=AsyncMock())
    retrieval = SimpleNamespace(ainvoke=AsyncMock(return_value=RetrievalDecision(action="skip")))
    structured_outputs = {
        RetrievalDecision: retrieval,
    }

    def with_structured_output(schema, **options):
        return structured_outputs[schema]

    model.with_structured_output.side_effect = with_structured_output
    memory = Memory(
        "memory-1", "Prefers morning appointments", "preference",
        datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    embedding_service = SimpleNamespace(
        model_name="test-model", embed_query=AsyncMock(return_value=(0.5,) * 384)
    )
    repo = SimpleNamespace(find_relevant=AsyncMock(return_value=(memory,)))
    child = SimpleNamespace(ainvoke=AsyncMock(return_value={"messages": [AIMessage("Final reply")]}))
    create_agent = Mock(return_value=child)
    evaluator = SimpleNamespace(evaluate=AsyncMock(return_value=EvaluationDecision("accept")))
    compile_graph = Mock(wraps=bootstrap.build_orchestrator_graph)
    def laya_unavailable(request):
        raise httpx.ConnectError("offline Laya fixture", request=request)

    laya_client = Mock(wraps=partial(httpx.AsyncClient, transport=httpx.MockTransport(laya_unavailable)))
    monkeypatch.setattr(bootstrap, "AsyncClient", laya_client)
    monkeypatch.setattr(bootstrap, "ChatOpenAI", Mock(return_value=model))
    monkeypatch.setattr(
        bootstrap, "create_mcp_client", Mock(return_value=SimpleNamespace(session=open_session))
    )
    monkeypatch.setattr(mcp_client, "load_mcp_tools", load_mcp_tools)
    monkeypatch.setattr(bootstrap, "DuckDBDatabase", Mock())
    monkeypatch.setattr(bootstrap, "DuckDBMemoryRepo", Mock(return_value=repo))
    monkeypatch.setattr(bootstrap, "TextEmbeddingService", Mock(return_value=embedding_service))
    build_evaluator = Mock(return_value=evaluator)
    monkeypatch.setattr(bootstrap, "build_evaluator", build_evaluator)
    monkeypatch.setattr(bootstrap, "build_orchestrator_graph", compile_graph)
    monkeypatch.setattr(childfactory, "create_agent", create_agent)

    settings = Settings(
        _env_file=None,
        litellm_base_url="http://gateway.test/v1",
        litellm_api_key="unused",
        litellm_timeout=23.0,
        litellm_max_retries=1,
        laya_timeout=2.5,
        workflow_max_attempts=4,
        context_soft_token_budget=2_000,
        context_max_memories=6,
        embedding_model="configured-embedding-model",
        telegram_bot_token="123456:offline-test",
        telegram_owner_user_id=1,
        google_oauth_credentials="unused-credentials.json",
        google_calendar_mcp_token_path="unused-token.json",
    )
    return SimpleNamespace(
        settings=settings, retrieval=retrieval, model=model,
        evaluator=evaluator, compile_graph=compile_graph, events=events,
        build_evaluator=build_evaluator,
        open_session=open_session, load_mcp_tools=load_mcp_tools, session=session,
        calendar_tools=calendar_tools, create_agent=create_agent, child=child,
        repo=repo, memory=memory, laya_client=laya_client,
    )


@pytest.fixture
def telegram_host(graph_runtime_dependencies, monkeypatch):
    dependencies = graph_runtime_dependencies
    host = SimpleNamespace(start=AsyncMock(), stop=AsyncMock())
    build_application = telegram_app.create_tg_app

    def create_tg_app(**kwargs):
        host.assistant = kwargs["assistant"]
        host.application = build_application(**kwargs)
        return host.application

    monkeypatch.setattr(telegram_app, "create_tg_app", create_tg_app)
    monkeypatch.setattr(TelegramBotService, "start", host.start)
    monkeypatch.setattr(TelegramBotService, "stop", host.stop)
    host.app = create_telegram_app(dependencies.settings)
    return host


async def run_telegram_message(application, *, text, user_id=1):
    handler = next(handler for handler in application.handlers[0] if isinstance(handler, MessageHandler))
    reply = AsyncMock()
    update = SimpleNamespace(
        effective_user=SimpleNamespace(id=user_id),
        effective_chat=SimpleNamespace(id=12),
        effective_message=SimpleNamespace(text=text, reply_text=reply),
    )
    context = SimpleNamespace(bot=SimpleNamespace(send_chat_action=AsyncMock()))
    await handler.callback(update, context)
    return reply


def track_registry_lookups(assistant_service, monkeypatch):
    registry = assistant_service._task_registry
    tracked = MagicMock(spec_set=dict)
    tracked.__getitem__.side_effect = registry.__getitem__
    monkeypatch.setattr(assistant_service, "_task_registry", tracked)
    return tracked.__getitem__


@pytest.mark.asyncio
async def test_missing_workflow_policy_fails_before_opening_db(graph_runtime_dependencies, monkeypatch):
    dependencies = graph_runtime_dependencies
    monkeypatch.delitem(TASK_POLICIES, TaskType.CALENDAR)

    with pytest.raises(ValueError, match="Missing context policies.*calendar"):
        async with bootstrap.create_runtime(dependencies.settings):
            pytest.fail("Runtime started without a context policy")

    bootstrap.DuckDBDatabase.assert_not_called()


@pytest.mark.asyncio
async def test_calendar_provider_yields_only_registered_tools(graph_runtime_dependencies):
    dependencies = graph_runtime_dependencies
    async with bootstrap.create_runtime(dependencies.settings) as assistant:
        configuration = assistant._task_registry[TaskType.CALENDAR]
        dependencies.open_session.assert_not_called()
        async with configuration.open_tools() as tools:
            assert tools == dependencies.calendar_tools
            assert dependencies.events == ["opened", "loaded"]

    assert dependencies.events == ["opened", "loaded", "closed"]
    dependencies.create_agent.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("task", [TaskType.CALENDAR, TaskType.GENERAL_CHAT])
async def test_telegram_routes_through_registry_and_graph(
    graph_runtime_dependencies, telegram_host, monkeypatch, task
):
    dependencies = graph_runtime_dependencies
    is_calendar = task == TaskType.CALENDAR
    sources = (ContextSource.RECENT_MESSAGES, ContextSource.USER_MEMORY) if is_calendar else ()
    dependencies.model.ainvoke.return_value = AIMessage(
        ContextPlan(task_type=task, sources=sources).model_dump_json()
    )
    request = "Friday works."
    history = ({"role": "assistant", "text": "Which date works?"},)

    async with telegram_host.app.router.lifespan_context(telegram_host.app):
        assistant = telegram_host.assistant
        dependencies.compile_graph.assert_called_once_with(ANY, evaluator=dependencies.evaluator)
        dependencies.build_evaluator.assert_called_once_with(dependencies.settings, dependencies.model)
        dependencies.open_session.assert_not_called()
        registry = assistant._task_registry
        bootstrap.ChatOpenAI.assert_called_once()
        model_options = bootstrap.ChatOpenAI.call_args.kwargs
        assert model_options["timeout"].read == 23.0
        assert model_options["max_retries"] == 1
        dependencies.laya_client.assert_called_once()
        laya_options = dependencies.laya_client.call_args.kwargs
        assert laya_options["base_url"] == dependencies.settings.litellm_base_url
        assert laya_options["timeout"] == 2.5
        assert laya_options["headers"]["Authorization"] == "Bearer unused"
        bootstrap.TextEmbeddingService.assert_called_once_with(model_name="configured-embedding-model")
        nodes = dependencies.compile_graph.call_args.args[0]
        assert nodes._soft_token_budget == 2_000
        invoke = AsyncMock(wraps=assistant._orchestrator.ainvoke)
        monkeypatch.setattr(assistant._orchestrator, "ainvoke", invoke)
        assert all(configuration.model is dependencies.model for configuration in registry.values())
        lookup = track_registry_lookups(assistant, monkeypatch)

        # Simulate a supplied history snapshot while conversation lookup is deferred.
        resolver = assistant._context_resolver
        resolve = resolver.resolve

        async def resolve_with_history(context):
            return await resolve(context.model_copy(update={"recent_messages": history}))

        monkeypatch.setattr(resolver, "resolve", resolve_with_history)
        reply = await run_telegram_message(telegram_host.application, text=request)

    telegram_host.start.assert_awaited_once()
    telegram_host.stop.assert_awaited_once()
    reply.assert_awaited_once_with("Final reply")
    dependencies.evaluator.evaluate.assert_awaited_once()
    lookup.assert_called_once_with(task)
    assert invoke.await_args.args[0]["max_attempts"] == 4
    assert set(registry) == {TaskType.CALENDAR, TaskType.GENERAL_CHAT}
    system, snapshot = dependencies.model.ainvoke.await_args.args[0]
    assert dependencies.model.ainvoke.await_args.kwargs == {"model": "orchestrator"}
    workflow_lines = system.content.split("registered task types:\n")[1].split("\n\n")[0]
    assert workflow_lines.splitlines() == [f"- {registered.value}" for registered in registry]
    assert json.loads(snapshot.content) == {
        "current_request": request,
        "recent_messages": list(history),
        "last_workflow": None,
        "pending_workflow": None,
    }
    dependencies.create_agent.assert_called_once_with(
        model=dependencies.model,
        tools=dependencies.calendar_tools if is_calendar else (),
        system_prompt=CALENDAR_PROMPT if is_calendar else FALLBACK_PROMPT,
        state_schema=SubgraphState,
        middleware=[childfactory.include_feedback, ANY],
    )
    dependencies.child.ainvoke.assert_awaited_once()
    child_input = dependencies.child.ainvoke.await_args.args[0]
    assert child_input["task_context"].tool_ids == (CALENDAR_TOOLS if is_calendar else ())
    assert child_input["task_context"].recent_messages == (history if is_calendar else ())
    memory_text = dependencies.memory.content
    assert child_input["task_context"].memory_texts == ((memory_text,) if is_calendar else ())
    prompt = child_input["messages"][0].text
    assert ("assistant: Which date works?" in prompt) == is_calendar
    assert (memory_text in prompt) == is_calendar
    if is_calendar:
        assert dependencies.repo.find_relevant.await_args.kwargs["limit"] == 6
        dependencies.open_session.assert_called_once_with("calendar")
        dependencies.load_mcp_tools.assert_awaited_once_with(dependencies.session)
        assert dependencies.events == ["opened", "loaded", "closed"]
    else:
        dependencies.open_session.assert_not_called()
        dependencies.load_mcp_tools.assert_not_awaited()
        dependencies.repo.find_relevant.assert_not_awaited()


@pytest.mark.asyncio
async def test_routing_abstention_replies_before_child_creation(
    graph_runtime_dependencies, telegram_host, monkeypatch
):
    dependencies = graph_runtime_dependencies
    dependencies.model.ainvoke.return_value = AIMessage("null")
    async with telegram_host.app.router.lifespan_context(telegram_host.app):
        lookup = track_registry_lookups(telegram_host.assistant, monkeypatch)
        reply = await run_telegram_message(telegram_host.application, text="Can you do it?")

    reply.assert_awaited_once_with("Could you clarify what you'd like me to do?")
    lookup.assert_not_called()
    dependencies.retrieval.ainvoke.assert_not_awaited()
    dependencies.create_agent.assert_not_called()
    dependencies.open_session.assert_not_called()
    dependencies.evaluator.evaluate.assert_not_awaited()


@pytest.mark.asyncio
async def test_telegram_rejects_non_owner_before_routing(graph_runtime_dependencies, telegram_host):
    dependencies = graph_runtime_dependencies
    async with telegram_host.app.router.lifespan_context(telegram_host.app):
        reply = await run_telegram_message(telegram_host.application, text="Hello.", user_id=2)

    reply.assert_not_awaited()
    dependencies.model.ainvoke.assert_not_awaited()
    dependencies.create_agent.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["start", "stop", None])
async def test_telegram_stops_before_runtime_resources_close(telegram_host, failure):
    def proxy_client():
        return bootstrap.ChatOpenAI.call_args.kwargs["http_async_client"]

    async def stop():
        assert not proxy_client().is_closed
        bootstrap.DuckDBDatabase.return_value.close.assert_not_called()
        if failure == "stop":
            raise RuntimeError("stop")

    telegram_host.stop.side_effect = stop
    if failure == "start":
        telegram_host.start.side_effect = RuntimeError("start")

    async def run_lifespan():
        async with telegram_host.app.router.lifespan_context(telegram_host.app):
            assert failure != "start"

    if failure:
        with pytest.raises(RuntimeError, match=failure):
            await run_lifespan()
    else:
        await run_lifespan()

    telegram_host.stop.assert_awaited_once()
    assert proxy_client().is_closed
    bootstrap.DuckDBDatabase.return_value.close.assert_called_once()


@pytest.mark.asyncio
async def test_telegram_never_starts_if_runtime_assembly_fails(graph_runtime_dependencies, telegram_host):
    graph_runtime_dependencies.compile_graph.side_effect = RuntimeError("compile")

    with pytest.raises(RuntimeError, match="compile"):
        async with telegram_host.app.router.lifespan_context(telegram_host.app):
            pytest.fail("Host started without an orchestrator graph")

    telegram_host.start.assert_not_awaited()
    telegram_host.stop.assert_not_awaited()
    assert bootstrap.ChatOpenAI.call_args.kwargs["http_async_client"].is_closed
    bootstrap.DuckDBDatabase.return_value.close.assert_called_once()


@pytest.mark.asyncio
async def test_telegram_closes_bot_when_application_initialization_fails():
    application = SimpleNamespace(
        updater=SimpleNamespace(start_polling=AsyncMock()),
        initialize=AsyncMock(side_effect=RuntimeError("initialize")),
        bot=SimpleNamespace(shutdown=AsyncMock()),
    )

    with pytest.raises(RuntimeError, match="initialize"):
        await TelegramBotService(application=application, drop_pending_updates=True).start()

    application.bot.shutdown.assert_awaited_once()
    application.updater.start_polling.assert_not_awaited()


def test_duckdb_closes_connection_when_schema_initialization_fails(monkeypatch):
    connection = Mock()
    monkeypatch.setattr(duckdb_database.duckdb, "connect", Mock(return_value=connection))
    monkeypatch.setattr(duckdb_database, "create_schema", Mock(side_effect=RuntimeError("schema")))

    with pytest.raises(RuntimeError, match="schema"):
        duckdb_database.DuckDBDatabase(path=":memory:")

    connection.close.assert_called_once()


@pytest.mark.asyncio
async def test_default_app_serves_health_without_starting_telegram(monkeypatch):
    from app.main import app

    start = AsyncMock()
    monkeypatch.setattr(TelegramBotService, "start", start)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://litkit.test"
        ) as client,
    ):
        response = await client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}
        assert not hasattr(app.state, "runtime")

    start.assert_not_awaited()
