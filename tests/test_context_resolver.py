from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from app.context.models.context import ContextPlan, ContextSource, Memory, RoutingContext, TaskType
from app.context.policies import TASK_POLICIES, policies_for_tasks
from app.context.repositories import MemoryRepo
from app.context.resolver import ContextResolver
from app.context.router import RequestRouter
from app.llm.embeddings import EmbeddingService


def test_policies_for_tasks_only_returns_registered_task_policies():
    policies = policies_for_tasks((TaskType.GENERAL_CHAT,), max_memories=4)

    assert tuple(policies) == (TaskType.GENERAL_CHAT,)
    assert policies[TaskType.GENERAL_CHAT].max_memories == 4
    assert policies[TaskType.GENERAL_CHAT].allowed_sources == TASK_POLICIES[TaskType.GENERAL_CHAT].allowed_sources


@pytest.mark.asyncio
async def test_resolver_without_storage_keeps_policy_checks_and_disables_lookups():
    router = Mock(spec=RequestRouter)
    resolver = ContextResolver(
        router=router,
        policies=policies_for_tasks(TASK_POLICIES, max_memories=0),
        embedding_service=None,
        memory_repo=None,
    )
    context = RoutingContext(current_request="What did I say?")
    router.route.return_value = ContextPlan(
        task_type=TaskType.GENERAL_CHAT,
        sources=(ContextSource.USER_MEMORY, ContextSource.RECENT_MESSAGES),
    )
    packet = await resolver.resolve(context)
    assert packet is not None
    assert packet.current_request == context.current_request
    assert packet.memories == packet.recent_messages == packet.allowed_resources == ()

    router.route.return_value = ContextPlan(
        task_type=TaskType.GENERAL_CHAT, sources=(ContextSource.EXTERNAL_STATE,)
    )
    with pytest.raises(ValueError, match="out of task scope"):
        await resolver.resolve(context)


@pytest.fixture
def context_dependencies():
    router = Mock(spec=RequestRouter)
    embedding_service = Mock(spec=EmbeddingService)
    repo = Mock(spec=MemoryRepo)
    resolver = ContextResolver(
        router=router,
        embedding_service=embedding_service,
        policies=policies_for_tasks(TASK_POLICIES, max_memories=3),
        memory_repo=repo,
    )
    return resolver, router, embedding_service, repo


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task", "sources"),
    [
        (TaskType.CALENDAR, (ContextSource.USER_MEMORY,)),
        (TaskType.GENERAL_CHAT, ()),
    ],
)
async def test_resolver_applies_context_plan(context_dependencies, task, sources):
    resolver, router, embedding_service, repo = context_dependencies
    router.route.return_value = ContextPlan(task_type=task, sources=sources)
    vector = (0.25,) * 384
    embedding_service.model_name = "test-embedding-model"
    embedding_service.embed_query.return_value = vector
    memory = Memory(
        id="memory-1",
        content="Prefers morning appointments",
        type="preference",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    repo.find_relevant.return_value = (memory,)
    request = "Can you help me plan tomorrow?"
    context = RoutingContext(current_request=request)

    packet = await resolver.resolve(context)

    router.route.assert_awaited_once_with(context)
    assert packet is not None
    assert packet.task_type == task
    assert packet.current_request == request
    assert packet.recent_messages == ()
    assert packet.allowed_resources == TASK_POLICIES[task].allowed_sources
    if ContextSource.USER_MEMORY in sources:
        embedding_service.embed_query.assert_awaited_once_with(text=request)
        repo.find_relevant.assert_awaited_once_with(
            embedding_model="test-embedding-model",
            query_embedding=vector,
            limit=3,
        )
        assert packet.memories == (memory,)
    else:
        embedding_service.embed_query.assert_not_called()
        repo.find_relevant.assert_not_called()
        assert packet.memories == ()

@pytest.mark.asyncio
async def test_disallowed_source_is_rejected_before_memory_lookup(context_dependencies):
    resolver, router, embedding_service, repo = context_dependencies
    router.route.return_value = ContextPlan(
        task_type=TaskType.CALENDAR,
        sources=(ContextSource.USER_MEMORY, ContextSource.EXTERNAL_STATE),
    )

    with pytest.raises(ValueError, match="Requested sources out of task scope"):
        await resolver.resolve(RoutingContext(current_request="Check my calendar."))

    embedding_service.embed_query.assert_not_called()
    repo.find_relevant.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("history", "sources"),
    [
        ((), (ContextSource.RECENT_MESSAGES,)),
        (({"role": "assistant", "text": "Which date works?"},), ()),
        (
            ({"role": "assistant", "text": "Which date works?"},),
            (ContextSource.RECENT_MESSAGES,),
        ),
    ],
)
async def test_pending_snapshot_preserves_history_when_requested(
    context_dependencies, history, sources
):
    resolver, router, _, _ = context_dependencies
    router.route.return_value = ContextPlan(task_type=TaskType.CALENDAR, sources=sources)
    context = RoutingContext(
        current_request="Friday works.",
        recent_messages=history,
        last_workflow=TaskType.CALENDAR,
        pending_workflow={"task_type": TaskType.CALENDAR, "awaiting": "new_date"},
    )

    packet = await resolver.resolve(context)

    assert packet is not None
    assert packet.recent_messages == (history if sources else ())
    router.route.assert_awaited_once_with(context)
