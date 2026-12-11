from collections.abc import Collection
from dataclasses import replace

from app.context.models.context import ContextSource, TaskContextPolicy, TaskType

_CONVERSATION_POLICY = TaskContextPolicy(
    allowed_sources=(ContextSource.RECENT_MESSAGES, ContextSource.USER_MEMORY),
)

TASK_POLICIES: dict[TaskType, TaskContextPolicy] = {
    TaskType.GENERAL_CHAT: _CONVERSATION_POLICY,
    TaskType.CALENDAR: _CONVERSATION_POLICY,
}


def policies_for_tasks(
    registered_tasks: Collection[TaskType], *, max_memories: int
) -> dict[TaskType, TaskContextPolicy]:
    missing_policies = set(registered_tasks) - TASK_POLICIES.keys()
    if missing_policies:
        missing = ", ".join(sorted(task.value for task in missing_policies))
        raise ValueError(f"Missing context policies for registered workflows: {missing}")
    return {
        task: replace(TASK_POLICIES[task], max_memories=max_memories)
        for task in registered_tasks
    }
