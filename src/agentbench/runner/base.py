"""Base Agent Runner interface across OpenAI SDK, LangGraph ReAct, and Simulation Agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from agentbench.environments.base import BaseTaskEnvironment
from agentbench.runner.tool_gateway import ToolGateway
from agentbench.schemas.task import TaskSpec
from agentbench.tracing.collector import TrialTraceCollector


@dataclass(slots=True)
class RunnerOutput:
    final_answer: str
    terminated_reason: str = "completed"


class BaseAgentAdapter(ABC):
    """Unified adapter contract decoupling Harness from specific Agent frameworks."""

    def __init__(self, agent_name: str) -> None:
        self.agent_name = agent_name

    @abstractmethod
    async def execute(
        self,
        task: TaskSpec,
        env: BaseTaskEnvironment,
        gateway: ToolGateway,
        collector: TrialTraceCollector,
        trial_index: int = 0,
    ) -> RunnerOutput:
        """Run multi-step interaction loop inside sandbox environment."""
