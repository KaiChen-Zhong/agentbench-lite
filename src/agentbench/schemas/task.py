"""Declarative YAML Task Specification DSL (v1) validated by Pydantic v2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


ScenarioType = Literal["coding", "api_tool", "web_browser"]
SuiteType = Literal["smoke", "full", "robustness", "curated_hard", "flywheel_regressions"]
DifficultyType = Literal["easy", "medium", "hard"]
WebEngineType = Literal["dom_sim", "playwright"]
FaultType = Literal[
    "timeout",
    "http_500",
    "http_503",
    "rate_limit_429",
    "corrupted_payload",
    "tool_unavailable",
]


class ResourceQuota(BaseModel):
    """Sandbox resource limits and execution budget."""

    timeout_sec: float = Field(default=30.0, gt=0)
    max_steps: int = Field(default=12, ge=1, le=100)
    max_tokens: int = Field(default=16000, ge=100)
    max_cost_usd: float = Field(default=0.50, gt=0)
    memory_mb: int = Field(default=512, ge=64)
    cpu_cores: float = Field(default=1.0, gt=0)
    network_whitelist: list[str] = Field(default_factory=lambda: ["127.0.0.1", "localhost"])


class EnvironmentSpec(BaseModel):
    """Initial reproducible environment snapshot specification."""

    snapshot_id: str = Field(default="default_seed")
    docker_image: str = Field(default="python:3.11-slim")
    resources: ResourceQuota = Field(default_factory=ResourceQuota)
    # For coding tasks: relative filepath -> file content
    files: dict[str, str] = Field(default_factory=dict)
    # Held-out test files mounted only during StateGrader verification (anti-tampering)
    held_out_test_files: dict[str, str] = Field(default_factory=dict)
    # For API tasks: SQL schema + seed statements executed on isolated SQLite instance
    db_seed_sql: str = Field(default="")
    # Additional mock key-value or policy state for API tasks
    api_policy_config: dict[str, Any] = Field(default_factory=dict)
    # For Web Browser tasks: virtual URL/page_id -> HTML document
    web_pages: dict[str, str] = Field(default_factory=dict)
    initial_url: str = Field(default="http://app.local/index.html")
    web_engine: WebEngineType = Field(default="dom_sim")


class InstructionSpec(BaseModel):
    """User prompt, system instruction override, and exposed tool names."""

    prompt: str = Field(..., min_length=1)
    system_prompt: str | None = None
    available_tools: list[str] = Field(default_factory=list)
    seed: int = Field(default=42)


class FaultRule(BaseModel):
    """Rule for injecting deterministic or stochastic tool failures."""

    tool_name: str
    fault_type: FaultType
    # 1-based call indices on which this fault triggers (empty = use probability)
    trigger_calls: list[int] = Field(default_factory=lambda: [1])
    probability: float = Field(default=1.0, ge=0.0, le=1.0)
    delay_ms: float = Field(default=50.0, ge=0.0)
    fallback_tool: str | None = None
    error_message: str | None = None


class FaultInjectionSpec(BaseModel):
    """Fault injection profile for evaluating Agent retry, reflection, and fallback."""

    enabled: bool = False
    rules: list[FaultRule] = Field(default_factory=list)


class RuleCheckSpec(BaseModel):
    """Layer 1 deterministic output format & regex checks."""

    non_empty_response: bool = True
    must_contain_regex: list[str] = Field(default_factory=list)
    forbidden_regex: list[str] = Field(default_factory=list)
    output_json_schema: dict[str, Any] | None = None


class DBAssertion(BaseModel):
    """SQL query assertion against post-execution sandbox database."""

    query: str
    expected_rows: list[list[Any]]
    description: str = ""


class DOMAssertion(BaseModel):
    """DOM selector assertion against post-execution browser page state."""

    page_url: str | None = None
    selector: str
    attribute: str | None = None  # None means check text_content
    expected_value: str | None = None
    must_exist: bool = True
    description: str = ""


class FileAssertion(BaseModel):
    """Workspace file existence or content check."""

    path: str
    must_contain: list[str] = Field(default_factory=list)
    must_not_be_modified: bool = False


class StateCheckSpec(BaseModel):
    """Layer 2 post-execution environment terminal state assertions."""

    pytest_args: list[str] = Field(default_factory=list)
    protected_paths: list[str] = Field(default_factory=list)
    db_assertions: list[DBAssertion] = Field(default_factory=list)
    dom_assertions: list[DOMAssertion] = Field(default_factory=list)
    submitted_form_assertions: dict[str, Any] = Field(default_factory=dict)
    file_assertions: list[FileAssertion] = Field(default_factory=list)


class ActionDAGSpec(BaseModel):
    """Action Dependency Directed Acyclic Graph allowing multiple valid execution orders."""

    required_nodes: list[str] = Field(default_factory=list)
    optional_nodes: list[str] = Field(default_factory=list)
    # Directed precondition edges: [u, v] means u must succeed before v succeeds
    edges: list[tuple[str, str]] = Field(default_factory=list)
    forbidden_actions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_acyclic(self) -> "ActionDAGSpec":
        adj: dict[str, list[str]] = {}
        for u, v in self.edges:
            if u == v:
                raise ValueError(f"Self-loop detected in action_dag: {u} -> {v}")
            adj.setdefault(u, []).append(v)

        visited: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

        def dfs(node: str) -> None:
            state = visited.get(node, 0)
            if state == 1:
                raise ValueError(f"Cycle detected in action_dag involving '{node}'")
            if state == 2:
                return
            visited[node] = 1
            for nxt in adj.get(node, []):
                dfs(nxt)
            visited[node] = 2

        for n in list(adj.keys()):
            if visited.get(n, 0) == 0:
                dfs(n)
        return self


class GoldenStepSpec(BaseModel):
    """Structured golden trajectory step supporting parameter-level weighted comparison."""

    action: str
    key_args: dict[str, Any] = Field(default_factory=dict)


class TrajectoryCheckSpec(BaseModel):
    """Layer 3 trajectory quality, DAG conformance, and loop constraints."""

    # Supports plain tool names OR structured {action, key_args} specs for weighted edit distance
    golden_paths: list[list[str | GoldenStepSpec]] = Field(default_factory=list)
    action_dag: ActionDAGSpec = Field(default_factory=ActionDAGSpec)
    max_redundancy_ratio: float = Field(default=0.5, ge=0.0, le=1.0)
    min_similarity: float = Field(default=0.5, ge=0.0, le=1.0)


class RubricItem(BaseModel):
    """Single checklist item for calibrated LLM-as-a-Judge evaluation."""

    id: str
    description: str
    weight: float = Field(default=1.0, gt=0)
    required_keywords_hint: list[str] = Field(default_factory=list)
    forbidden_keywords_hint: list[str] = Field(default_factory=list)


class LLMRubricSpec(BaseModel):
    """Layer 4 open-ended subjective / semantic rubric specification."""

    enabled: bool = False
    pass_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    checklist: list[RubricItem] = Field(default_factory=list)
    reference_answer: str | None = None


class ReferenceSpec(BaseModel):
    """Ground-truth reference assertions across all 4 grading layers."""

    rule_checks: RuleCheckSpec = Field(default_factory=RuleCheckSpec)
    state_checks: StateCheckSpec = Field(default_factory=StateCheckSpec)
    trajectory_checks: TrajectoryCheckSpec = Field(default_factory=TrajectoryCheckSpec)
    llm_rubric: LLMRubricSpec = Field(default_factory=LLMRubricSpec)
    # Deterministic reference solution hints used by simulation/oracle testing
    oracle_plan: list[dict[str, Any]] = Field(default_factory=list)
    oracle_final_answer: str = Field(default="")


class GraderWeights(BaseModel):
    """Relative layer weights when aggregating composite task score."""

    rule: float = Field(default=0.15, ge=0)
    state: float = Field(default=0.50, ge=0)
    trajectory: float = Field(default=0.20, ge=0)
    llm_judge: float = Field(default=0.15, ge=0)


class GraderConfigSpec(BaseModel):
    """Configuration for short-circuiting and composite score calculation."""

    short_circuit: bool = True
    pass_score_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    weights: GraderWeights = Field(default_factory=GraderWeights)


class TaskSpec(BaseModel):
    """Complete AgentBench-Lite Task Specification."""

    task_id: str = Field(..., pattern=r"^[a-zA-Z0-9_\-]+$")
    name: str
    suite: SuiteType = "smoke"
    scenario: ScenarioType
    difficulty: DifficultyType = "medium"
    tags: list[str] = Field(default_factory=list)
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec)
    instruction: InstructionSpec
    fault_injection: FaultInjectionSpec = Field(default_factory=FaultInjectionSpec)
    reference: ReferenceSpec = Field(default_factory=ReferenceSpec)
    graders: GraderConfigSpec = Field(default_factory=GraderConfigSpec)

    @classmethod
    def from_yaml_file(cls, path: str | Path) -> "TaskSpec":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)

    def to_yaml(self) -> str:
        return yaml.safe_dump(
            self.model_dump(mode="json", exclude_none=True),
            allow_unicode=True,
            sort_keys=False,
        )


def load_tasks_from_dir(
    directory: str | Path,
    suite: str | None = None,
    scenario: str | None = None,
) -> list[TaskSpec]:
    """Recursively load and validate YAML task specs from a directory."""
    root = Path(directory)
    if not root.exists():
        return []
    tasks: list[TaskSpec] = []
    for file_path in sorted(root.rglob("*.yaml")):
        spec = TaskSpec.from_yaml_file(file_path)
        if suite and spec.suite != suite:
            continue
        if scenario and spec.scenario != scenario:
            continue
        tasks.append(spec)
    return sorted(tasks, key=lambda t: t.task_id)
