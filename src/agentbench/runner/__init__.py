"""Runner factory & package exports."""

from __future__ import annotations

from agentbench.config import HarnessConfig
from agentbench.runner.base import BaseAgentAdapter, RunnerOutput
from agentbench.runner.benchmark_agents import AGENT_PROFILES, BenchmarkSimAgent
from agentbench.runner.langgraph_adapter import LangGraphReActAdapter, ReActGraphState
from agentbench.runner.openai_adapter import OpenAIAgentsAdapter
from agentbench.runner.tool_gateway import ToolCallOutcome, ToolGateway


def create_agent_adapter(agent_spec: str, config: HarnessConfig) -> BaseAgentAdapter:
    """
    Create Agent adapter by spec string:
    - `openai:<model>` -> OpenAIAgentsAdapter
    - `<sim_profile>` (e.g. `baseline_v1`, `oracle`, `candidate_regressed`) -> BenchmarkSimAgent
    """
    if agent_spec.startswith("openai:"):
        model_name = agent_spec.split(":", 1)[1]
        return OpenAIAgentsAdapter(
            model=model_name,
            api_key=config.openai_api_key,
            base_url=config.openai_base_url,
        )
    if ":" in agent_spec:
        profile_name, salt = agent_spec.split(":", 1)
        if profile_name in AGENT_PROFILES:
            return BenchmarkSimAgent(profile_name=profile_name, salt=salt)
    return BenchmarkSimAgent(profile_name=agent_spec)


__all__ = [
    "BaseAgentAdapter",
    "RunnerOutput",
    "ToolGateway",
    "ToolCallOutcome",
    "OpenAIAgentsAdapter",
    "LangGraphReActAdapter",
    "ReActGraphState",
    "BenchmarkSimAgent",
    "AGENT_PROFILES",
    "create_agent_adapter",
]
