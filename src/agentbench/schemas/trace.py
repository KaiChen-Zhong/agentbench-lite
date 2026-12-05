"""OpenTelemetry-compatible Trace & ReAct Trajectory step data models."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class TrajectoryStep(BaseModel):
    """Normalized Thought -> Action -> Observation step within an Agent trial."""

    step_index: int = Field(..., ge=1)
    span_id: str = ""
    thought: str = ""
    action: str
    args: dict[str, Any] = Field(default_factory=dict)
    observation: str = ""
    is_error: bool = False
    error_type: str | None = None
    injected_fault: str | None = None
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    timestamp_ms: int = 0


class OTelSpanRecord(BaseModel):
    """Serializable OpenTelemetry span record for persistence & Langfuse export."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    name: str
    kind: Literal["TRIAL", "LLM", "TOOL", "GRADER", "SANDBOX"] = "TOOL"
    start_time_ns: int
    end_time_ns: int
    status_code: Literal["OK", "ERROR"] = "OK"
    attributes: dict[str, Any] = Field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return max(0.0, (self.end_time_ns - self.start_time_ns) / 1_000_000.0)


class AgentTrace(BaseModel):
    """Complete execution trace captured for a single Trial."""

    trace_id: str
    task_id: str
    trial_index: int = 0
    agent_name: str = "default-agent"
    env_initial_fingerprint: str = ""
    env_final_fingerprint: str = ""
    sandbox_reset_ms: float = 0.0
    steps: list[TrajectoryStep] = Field(default_factory=list)
    spans: list[OTelSpanRecord] = Field(default_factory=list)
    final_answer: str = ""
    terminated_reason: Literal[
        "completed", "max_steps", "timeout", "budget_exceeded", "runtime_error"
    ] = "completed"
    total_latency_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    estimated_cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def action_sequence(self) -> list[str]:
        return [s.action for s in self.steps]

    @property
    def successful_actions(self) -> list[str]:
        return [s.action for s in self.steps if not s.is_error]
