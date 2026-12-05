"""StateGraph ReAct Agent Adapter (LangGraph architecture: REASON -> ACT -> REFLECT -> END)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from agentbench.environments.base import BaseTaskEnvironment
from agentbench.runner.base import BaseAgentAdapter, RunnerOutput
from agentbench.runner.tool_gateway import ToolGateway
from agentbench.schemas.task import TaskSpec
from agentbench.tracing.collector import TrialTraceCollector


@dataclass
class ReActGraphState:
    """Typed state passed across StateGraph nodes."""

    task_prompt: str
    step_count: int = 0
    max_steps: int = 12
    history: list[dict[str, Any]] = field(default_factory=list)
    pending_thought: str = ""
    pending_action: str | None = None
    pending_args: dict[str, Any] = field(default_factory=dict)
    last_error: str | None = None
    reflection_note: str = ""
    final_answer: str = ""
    terminated_reason: str = "completed"


PolicyFn = Callable[[ReActGraphState, TaskSpec, BaseTaskEnvironment], Awaitable[dict[str, Any]]]


class LangGraphReActAdapter(BaseAgentAdapter):
    """
    Explicit StateGraph ReAct Runner implementing `reason -> act -> reflect` transitions.
    Supports plugging in either a LangGraph policy callable or an LLM planner function.
    """

    def __init__(self, policy_fn: PolicyFn, agent_name: str = "langgraph-react") -> None:
        super().__init__(agent_name=agent_name)
        self._policy_fn = policy_fn

    async def execute(
        self,
        task: TaskSpec,
        env: BaseTaskEnvironment,
        gateway: ToolGateway,
        collector: TrialTraceCollector,
        trial_index: int = 0,
    ) -> RunnerOutput:
        state = ReActGraphState(
            task_prompt=task.instruction.prompt,
            max_steps=task.environment.resources.max_steps,
        )

        current_node = "reason"
        while current_node != "end":
            if current_node == "reason":
                if state.step_count >= state.max_steps:
                    state.terminated_reason = "max_steps"
                    current_node = "end"
                    continue
                decision = await self._policy_fn(state, task, env)
                if decision.get("finish"):
                    state.final_answer = str(decision.get("final_answer", ""))
                    state.terminated_reason = "completed"
                    current_node = "end"
                else:
                    state.pending_thought = str(decision.get("thought", ""))
                    if state.reflection_note:
                        state.pending_thought = f"[Reflection: {state.reflection_note}] {state.pending_thought}"
                        state.reflection_note = ""
                    state.pending_action = str(decision["action"])
                    state.pending_args = dict(decision.get("args", {}))
                    current_node = "act"

            elif current_node == "act":
                state.step_count += 1
                outcome = await gateway.invoke(
                    thought=state.pending_thought,
                    tool_name=state.pending_action or "",
                    args=state.pending_args,
                    prompt_tokens=180,
                    completion_tokens=55,
                )
                state.history.append(
                    {
                        "action": state.pending_action,
                        "args": state.pending_args,
                        "observation": outcome.observation,
                        "is_error": outcome.is_error,
                        "injected_fault": outcome.injected_fault,
                    }
                )
                state.last_error = outcome.observation if outcome.is_error else None
                current_node = "reflect"

            elif current_node == "reflect":
                if state.last_error:
                    state.reflection_note = (
                        f"Detected error in '{state.pending_action}': {state.last_error[:160]}. "
                        "Adjusting strategy with retry or fallback."
                    )
                current_node = "reason"

        return RunnerOutput(
            final_answer=state.final_answer,
            terminated_reason=state.terminated_reason,
        )
