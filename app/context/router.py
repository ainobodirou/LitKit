from typing import Protocol

from app.context.models.context import ContextPlan, RoutingContext


class RequestRouter(Protocol):
    async def route(self, routing_context: RoutingContext) -> ContextPlan | None:
        """Return a context plan or abstain when the route is unclear."""
        ...
