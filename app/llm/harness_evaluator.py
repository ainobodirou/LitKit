import json
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

from httpx import HTTPError
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from openai import OpenAIError
from pydantic import TypeAdapter, ValidationError

from app.assistant.prompts import CALENDAR_REVIEW_PROMPT, HARNESS_REVIEW_PROMPT
from app.assistant.state.orchestrator import ChildOutcome, EvaluationDecision
from app.assistant.policies.calendar import validate_calendar_text
from app.mcp.google_calendar import GOOGLE_READ_TOOLS, CalendarRead
from app.llm.models import ModelRole

logger = logging.getLogger(__name__)
_DECISION = TypeAdapter(EvaluationDecision)


class HarnessEvaluator:
    """Review each draft with only the evidence produced by local read adapters."""

    def __init__(self, model: BaseChatModel, *, calendar_zone: ZoneInfo | None = None) -> None:
        self._model = model
        self._calendar_zone = calendar_zone

    async def evaluate(
        self, *, request: str, outcome: ChildOutcome, feedback: str | None
    ) -> EvaluationDecision:
        prompt = HARNESS_REVIEW_PROMPT
        payload: dict[str, object] = {
            "request": request,
            "candidate_reply": outcome.candidate_reply,
            "previous_feedback": feedback,
        }
        receipts = outcome.prior_tool_results + outcome.tool_results
        calendar_task = outcome.available_tool_ids == GOOGLE_READ_TOOLS
        if not calendar_task and (receipts or outcome.tool_calls):
            return EvaluationDecision("blocked")
        if calendar_task:
            calls = {(call.get("id"), call["name"]) for call in outcome.tool_calls}
            results = {(result.tool_call_id, result.name) for result in outcome.tool_results}
            if (
                calls != results or len(calls) != len(outcome.tool_calls)
                or len(results) != len(outcome.tool_results)
                or not validate_calendar_text(outcome.candidate_reply)
            ):
                return EvaluationDecision("blocked")
            reads = []
            for receipt in receipts:
                read = receipt.artifact
                if (
                    receipt.status != "success" or not isinstance(read, CalendarRead)
                    or read.tool not in GOOGLE_READ_TOOLS or read.tool != receipt.name
                ):
                    return EvaluationDecision("blocked", reply="I couldn't verify the Google Calendar read.")
                reads.append({"tool": read.tool, "result": read.result})
            prompt = CALENDAR_REVIEW_PROMPT
            payload["calendar_reads"] = reads
            if self._calendar_zone:
                payload["now"] = datetime.now(self._calendar_zone).isoformat(timespec="minutes")
                payload["timezone"] = self._calendar_zone.key
        try:
            response = await self._model.ainvoke(
                [
                    SystemMessage(content=prompt),
                    HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
                ],
                model=ModelRole.ORCHESTRATOR.value,
            )
            decision = _DECISION.validate_json(response.text)
        except (ValidationError, OpenAIError, HTTPError) as error:
            logger.warning("Reply review failed (%s)", type(error).__name__)
            return EvaluationDecision("blocked", reply="I couldn't verify the reply. Please try again.")

        logger.info("Reply review verdict: %s", decision.verdict)
        if calendar_task and not all(
            validate_calendar_text(value or "") for value in (decision.feedback, decision.reply)
        ):
            return EvaluationDecision("blocked")
        if decision.verdict == "accept":
            if not outcome.candidate_reply.strip():
                return EvaluationDecision("repair", feedback="Provide a nonempty reply to the user.")
            return EvaluationDecision("accept")
        if decision.verdict == "repair":
            if not decision.feedback or not decision.feedback.strip():
                return EvaluationDecision("blocked")
            return EvaluationDecision("repair", feedback=decision.feedback)
        if decision.verdict == "needs_input":
            return EvaluationDecision("needs_input", reply=(decision.reply or "").strip() or None)
        return EvaluationDecision("blocked")
