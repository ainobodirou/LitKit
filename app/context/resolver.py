from collections.abc import Mapping

from app.context.models.context import (
    ContextPacket,
    ContextPlan,
    ContextSource,
    RoutingContext,
    TaskContextPolicy,
    TaskType,
)
from app.context.repositories import MemoryRepo
from app.context.router import RequestRouter
from app.llm.embeddings import EmbeddingService


class ContextResolver:
    def __init__(
        self,
        *,
        router: RequestRouter,
        embedding_service: EmbeddingService,
        policies: Mapping[TaskType, TaskContextPolicy],
        memory_repo: MemoryRepo,
    ) -> None:
        self._policies = dict(policies)
        self._router = router
        self._embedding_service = embedding_service
        self._memory_repo = memory_repo

    async def resolve(self, routing_context: RoutingContext) -> ContextPacket | None:
        plan = await self._router.route(routing_context)
        if plan is None:
            return None
        policy = self._approve(plan)
        return await self._build_context(routing_context, plan, policy)

    def _approve(self, plan: ContextPlan) -> TaskContextPolicy:
        policy = self._policies.get(plan.task_type)
        if policy is None:
            raise ValueError(f"No policy defined for {plan.task_type.value}")
        if not set(plan.sources).issubset(policy.allowed_sources):
            raise ValueError("Requested sources out of task scope")
        return policy

    async def _build_context(
        self,
        routing_context: RoutingContext,
        plan: ContextPlan,
        policy: TaskContextPolicy,
    ) -> ContextPacket:
        recent_messages = ()
        if ContextSource.RECENT_MESSAGES in plan.sources:
            recent_messages = routing_context.recent_messages or ()

        memories = ()
        if ContextSource.USER_MEMORY in plan.sources:
            query_embedding = await self._embedding_service.embed_query(
                text=routing_context.current_request
            )
            memories = await self._memory_repo.find_relevant(
                embedding_model=self._embedding_service.model_name,
                query_embedding=query_embedding,
                limit=policy.max_memories,
            )

        return ContextPacket(
            task_type=plan.task_type,
            recent_messages=recent_messages,
            current_request=routing_context.current_request,
            memories=memories,
            allowed_resources=policy.allowed_sources,
        )
