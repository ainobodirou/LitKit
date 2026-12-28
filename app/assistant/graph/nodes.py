import json
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, replace
from typing import Literal, Protocol

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolCall, ToolMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel

from app.assistant.state.subgraph import SubgraphState
from app.assistant.graph.interfaceGraph import IOrchestrationGraph
from app.assistant.childfactory import ChildFactory
from app.assistant.models.task_config import TaskConfiguration
from app.assistant.state.orchestrator import (
    ChildOutcome,
    EvaluationDecision,
    OrchestratorState,
    PreparedContext,
    RetrievedContext,
)
from app.assistant.prompts import CONTEXT_DISTILLATION_PROMPT, RETRIEVAL_DECISION_PROMPT
from app.context.models.context import ContextSource

ESTIMATED_BYTES_PER_TOKEN = 4
##Retrieval decision class for deciding on current context distillation
##Has only 1 consumer: exceeds_budget 

class RetrievalDecision(BaseModel):
    action: Literal["skip", "lookup"]
    source: ContextSource | None = None
    query: str | None = None

#Count payload tokens using conventional rule for ienglish prose: 4 characters per token 
#Needs calibration in v2 and handling other languages comparably

def exceeds_budget(context: PreparedContext, *, soft_token_budget: int) -> bool:
    payload = json.dumps(asdict(context), ensure_ascii=False, separators=(",", ":"))
    return len(payload.encode("utf-8")) > soft_token_budget * ESTIMATED_BYTES_PER_TOKEN


async def _compact_text(
    configuration: TaskConfiguration,
    context: PreparedContext,
    target: Literal["retrieved_context.text", "current_request"],
    original: str,
) -> str:
    payload = json.dumps(
        {"target": target, "context": asdict(context)},
        ensure_ascii=False,
    )
    response = await configuration.model.ainvoke(
        [
            SystemMessage(content=CONTEXT_DISTILLATION_PROMPT),
            HumanMessage(content=payload),
        ],
        model=configuration.distiller.value,
        temperature=configuration.distiller_temperature,
    )
    compacted = response.text.strip()
    if compacted and len(compacted.encode("utf-8")) < len(original.encode("utf-8")):
        return compacted
    return original


class OutcomeEvaluator(Protocol):
    async def evaluate(
        self, *, request: str, outcome: ChildOutcome, feedback: str | None
    ) -> EvaluationDecision:
        """Evaluate one completed child attempt."""
        ...


@dataclass(frozen=True)
class AttemptRuntime:
    child: CompiledStateGraph
    evaluator: OutcomeEvaluator


class OrchestrationNodes(IOrchestrationGraph):

    ##OrchestrationNodes: implements OrchestrationGraph interface, that defines signatures of 
    # methods needed by graph builder. Orchestration entry graph node.

    def __init__(
        self,
        *,
        child_factory: ChildFactory,
        soft_token_budget: int,
    ) -> None:
        self._child_factory = child_factory
        self._soft_token_budget = soft_token_budget

    ##(Optional LLM reasoning step) Review the context packet, enrich or skip based on model response
    async def review_and_retrieve(self, state: OrchestratorState) -> dict[str, object]:
        packet = state["ctx_packet"]
        allowed_resources = packet.allowed_resources
        if not allowed_resources:
            return {}

        configuration = state["configuration"]
        model = configuration.model.with_structured_output(
            RetrievalDecision,
            method="function_calling",
        )
        response = await model.ainvoke(
            [
                SystemMessage(content=RETRIEVAL_DECISION_PROMPT),
                HumanMessage(
                    content=json.dumps(
                        {
                            "task_type": packet.task_type.value,
                            "current_request": packet.current_request,
                            "allowed_resources": [source.value for source in allowed_resources],
                        },
                        ensure_ascii=False,
                    )
                ),
            ],
            model=configuration.reviewer.value,
        )
        decision = RetrievalDecision.model_validate(response)
        if decision.action == "skip":
            return {}

        source = decision.source
        query = decision.query.strip() if decision.query else ""
        if source is None or source not in allowed_resources:
            raise ValueError("The proposed lookup source is outside the allowed resources.")
        if not query:
            raise ValueError("A lookup requires a nonempty query.")

        return {"retrieved_context": await self.retrieve_helper(source, query)}

    ## Helper method for document retrieval
    async def retrieve_helper(
        self, source: ContextSource, query: str
    ) -> RetrievedContext | None:
        """Placeholder for retrieving data from a validated source."""
        return None

    ## Distill the original context packet and retrieved context
    ## Compact the retrieved text by default
    ## On soft budget violation - compact the current request aswell
    
    async def distill_context(self, state: OrchestratorState) -> dict[str, object]:
        packet = state["ctx_packet"]
        configuration = state["configuration"]
        retrieved = state.get("retrieved_context")
        prepared = PreparedContext(
            current_request=packet.current_request,
            retrieved_context=retrieved,
            feedback=state.get("feedback"),
            tool_ids=configuration.approved_tool_ids,
            recent_messages=packet.recent_messages,
            memory_texts=tuple(memory.content for memory in packet.memories),
        )
        if not exceeds_budget(prepared, soft_token_budget=self._soft_token_budget):
            return {"prepared_context": prepared}

        if retrieved and retrieved.text:
            compacted = await _compact_text(
                configuration, prepared, "retrieved_context.text", retrieved.text
            )
            prepared = replace(prepared, retrieved_context=replace(retrieved, text=compacted))

        if exceeds_budget(prepared, soft_token_budget=self._soft_token_budget):
            compacted = await _compact_text(
                configuration, prepared, "current_request", prepared.current_request
            )
            prepared = replace(prepared, current_request=compacted)

        return {"prepared_context": prepared}

    @asynccontextmanager
    async def create_child(
        self, configuration: TaskConfiguration
    ) -> AsyncIterator[CompiledStateGraph]:
        async with configuration.open_tools() as tools:
            yield self._child_factory.build(configuration, tools=tools)

    async def execute_subgraph(
        self, state: OrchestratorState, runtime: Runtime[AttemptRuntime]
    ) -> dict[str, object]:
        prepared = replace(state["prepared_context"], feedback=state.get("feedback"))
        sections = [f"User request:\n{prepared.current_request}"]
        if prepared.recent_messages:
            history = "\n".join(
                f"{message['role']}: {message['text']}" for message in prepared.recent_messages
            )
            sections.append(f"Recent messages:\n{history}")
        if prepared.memory_texts:
            memories = "\n".join(prepared.memory_texts)
            sections.append(f"Relevant memories:\n{memories}")
        if prepared.retrieved_context:
            sections.append(f"Retrieved context:\n{prepared.retrieved_context.text}")
        previous = state.get("outcome")
        receipts = ()
        if previous:
            sections.append(f"Previous candidate reply:\n{previous.candidate_reply}")
            receipts = previous.prior_tool_results + previous.tool_results
            if receipts:
                results = "\n".join(
                    f"{receipt.name}: {receipt.text}" for receipt in receipts
                )
                sections.append(f"Previous tool results:\n{results}")

        child_input: SubgraphState = {
            "messages": [HumanMessage(content="\n\n".join(sections))],
            "task_context": prepared,
            "feedback": prepared.feedback,
        }
        result = await runtime.context.child.ainvoke(child_input)
        messages = result["messages"]
        outcome = ChildOutcome(
            candidate_reply=next(
                (
                    message.text
                    for message in reversed(messages)
                    if isinstance(message, AIMessage)
                    and not message.tool_calls
                    and message.text
                ),
                "",
            ),
            tool_calls=tuple(
                call
                for message in messages
                if isinstance(message, AIMessage)
                for call in message.tool_calls
            ),
            tool_results=tuple(
                message for message in messages if isinstance(message, ToolMessage)
            ),
            available_tool_ids=prepared.tool_ids,
            prior_tool_results=receipts,
        )
        return {"outcome": outcome, "max_attempts": state["max_attempts"] - 1}

    async def evaluate(
        self, state: OrchestratorState, runtime: Runtime[AttemptRuntime]
    ) -> dict[str, object]:
        outcome = state["outcome"]
        packet = state["ctx_packet"]
        configuration = state["configuration"]
        write_calls = tuple(
            call for call in outcome.tool_calls
            if call.get("name") in configuration.workflow_policy.write_tool_ids
        )
        if write_calls and not configuration.workflow_policy.validate_tool_results(
            write_calls, outcome.tool_results
        ):
            return {
                "verdict": "blocked",
                "reply": "I couldn't confirm the requested tool change. Check the result before trying again.",
            }

        decision = await runtime.context.evaluator.evaluate(
            request=packet.current_request,
            outcome=outcome,
            feedback=state.get("feedback"),
        )
        if decision.verdict == "accept":
            return {"verdict": "accept", "reply": decision.reply or outcome.candidate_reply}

        update: dict[str, object] = {"verdict": decision.verdict}
        if decision.feedback is not None:
            update["feedback"] = decision.feedback

        if decision.verdict == "repair":
            if not configuration.workflow_policy.allow_retry(
                decision=decision, outcome=outcome
            ):
                if decision.reply and decision.reply.strip():
                    update.update(verdict="accept", reply=decision.reply)
                else:
                    update.update(
                        verdict="blocked",
                        reply="The requested change completed, but I couldn't produce a verified summary.",
                    )
            elif state["max_attempts"] == 0:
                update.update(
                    verdict="exhausted",
                    reply=decision.reply or "I couldn't complete the request within the attempt limit.",
                )
            return update

        if decision.verdict == "needs_input":
            update["reply"] = decision.reply or "Could you clarify what you'd like me to do?"
        else:
            update["reply"] = decision.reply or "I couldn't complete the request."
        return update
