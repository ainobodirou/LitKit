from collections.abc import Awaitable, Callable, Sequence

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, ModelResponse, before_agent, wrap_model_call
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from app.assistant.models.task_config import TaskConfiguration
from app.assistant.state.subgraph import SubgraphState


@before_agent(state_schema=SubgraphState)
async def include_feedback(
    state: SubgraphState, runtime: Runtime
) -> dict[str, object] | None:
    feedback = state.get("feedback")
    if feedback:
        return {
            "messages": [
                HumanMessage(content=f"Evaluator feedback for this attempt:\n{feedback}")
            ]
        }
    return None


class ChildFactory:
    def build(
        self,
        configuration: TaskConfiguration,
        *,
        tools: Sequence[BaseTool],
        state_schema: type[SubgraphState] = SubgraphState,
    ) -> CompiledStateGraph:
        @wrap_model_call
        async def use_child_alias(
            request: ModelRequest,
            handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
        ) -> ModelResponse:
            return await handler(request.override(model_settings={
                **request.model_settings,
                "model": configuration.child.value,
                "temperature": configuration.child_temperature,
            }))

        prompt = configuration.system_prompt
        return create_agent(
            model=configuration.model,
            tools=tools,
            system_prompt=prompt() if callable(prompt) else prompt,
            state_schema=state_schema,
            middleware=[include_feedback, use_child_alias],
        )
