"""Evaluation results, 4-layer grader outputs, stability metrics, and CI Gate verdicts."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

from agentbench.schemas.trace import AgentTrace


FirstErrorCategory = Literal[
    "FORBIDDEN_TOOL",
    "HALLUCINATED_TOOL_OR_SCHEMA",
    "DAG_PRECONDITION_VIOLATION",
    "DEAD_LOOP_START",
    "UNRECOVERED_PATH_DIVERGENCE",
    "TERMINAL_STATE_MISMATCH",
]


class LayerGradeResult(BaseModel):
    """Result from a single grader layer (Rule / State / Trajectory / LLM Judge)."""

    layer: Literal["rule", "state", "trajectory", "llm_judge"]
    passed: bool
    score: float = Field(..., ge=0.0, le=1.0)
    skipped: bool = False
    short_circuited: bool = False
    latency_ms: float = 0.0
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class TrajectoryDiagnostics(BaseModel):
    """Detailed trajectory evaluation metrics including DAG, Edit Distance, and First Error Step."""

    dag_valid: bool = True
    required_coverage: float = 1.0
    violated_edges: list[tuple[str, str]] = Field(default_factory=list)
    forbidden_triggered: list[str] = Field(default_factory=list)
    tool_precision: float = 1.0
    tool_recall: float = 1.0
    tool_f1: float = 1.0
    param_accuracy: float = 1.0
    normalized_edit_similarity: float = 1.0
    matched_golden_path: list[str] = Field(default_factory=list)
    step_redundancy_ratio: float = 0.0
    dead_loop_detected: bool = False
    first_error_step: int | None = None
    first_error_category: FirstErrorCategory | None = None
    first_error_detail: str = ""


class RobustnessMetrics(BaseModel):
    """Fault injection resilience sub-scores."""

    faults_injected: int = 0
    recovered: bool = True
    retry_discipline_score: float = 1.0
    reflection_or_fallback_score: float = 1.0
    robustness_score: float = 1.0


class TrialEvaluation(BaseModel):
    """Complete evaluation outcome for one execution trial of a task."""

    run_id: str
    task_id: str
    scenario: str
    trial_index: int = 0
    passed: bool
    composite_score: float = Field(..., ge=0.0, le=1.0)
    short_circuit_layer: str | None = None
    llm_judge_invoked: bool = False
    layer_results: dict[str, LayerGradeResult] = Field(default_factory=dict)
    trajectory_diagnostics: TrajectoryDiagnostics = Field(default_factory=TrajectoryDiagnostics)
    robustness: RobustnessMetrics | None = None
    trace: AgentTrace
    trace_artifact_uri: str | None = None


class RunJobStatus(BaseModel):
    """Async evaluation job tracking status & checkpoint progress."""

    job_id: str
    run_id: str
    suite: str
    agent_name: str
    status: Literal["QUEUED", "RUNNING", "COMPLETED", "FAILED", "CANCELLED"] = "QUEUED"
    total_trials: int = 0
    completed_trials: int = 0
    passed_trials: int = 0
    failed_trials: int = 0
    resumed_from_checkpoint: int = 0
    current_task_id: str | None = None
    error_message: str | None = None
    created_at: str = ""
    updated_at: str = ""


class JudgeCalibrationReport(BaseModel):
    """Statistical alignment report validating LLM-as-a-Judge against human Golden Set."""

    judge_mode: str
    golden_set_size: int
    binary_agreement: float
    cohens_kappa: float
    spearman_rho: float
    mean_absolute_error: float
    position_swap_consistency: float
    meets_release_gate: bool
    min_kappa_threshold: float = 0.75
    confusion_matrix: dict[str, int] = Field(default_factory=dict)
    mismatched_sample_ids: list[str] = Field(default_factory=list)


class TaskStabilitySummary(BaseModel):
    """Aggregated multi-trial stability summary for a single task (pass@k & pass^k)."""

    task_id: str
    task_name: str
    scenario: str
    num_trials: int
    num_passed: int
    mean_score: float
    env_fingerprints_identical: bool = True
    pass_at_1: float
    pass_at_k: dict[int, float] = Field(default_factory=dict)
    pass_hat_k: dict[int, float] = Field(default_factory=dict)
    first_error_steps: list[int] = Field(default_factory=list)
    llm_judge_calls: int = 0


class EvaluationRunSummary(BaseModel):
    """Top-level report for an entire evaluation run across a task suite."""

    run_id: str
    agent_name: str
    suite: str
    created_at: str
    concurrency: int
    trials_per_task: int = 1
    total_tasks: int
    total_trials: int
    passed_trials: int
    overall_pass_rate: float
    mean_composite_score: float
    pass_at_1: float
    pass_at_3: float | None = None
    pass_hat_3: float | None = None
    mean_robustness_score: float | None = None
    wall_clock_sec: float
    avg_sandbox_reset_ms: float
    p99_sandbox_reset_ms: float
    env_zero_drift_verified: bool = True
    llm_judge_invoked_count: int = 0
    llm_judge_eligible_without_short_circuit: int = 0
    judge_calls_saved_ratio: float = 0.0
    scenario_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)
    task_summaries: list[TaskStabilitySummary] = Field(default_factory=list)


class BootstrapGateVerdict(BaseModel):
    """Statistical CI Quality Gate decision comparing Candidate Run vs Baseline Run."""

    verdict: Literal["PASS", "WARN_PASS", "BLOCK"]
    exit_code: int
    baseline_run_id: str
    candidate_run_id: str
    num_paired_tasks: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    observed_delta: float
    ci_lower: float
    ci_upper: float
    confidence_level: float = 0.95
    p_value_degradation: float
    max_allowed_drop: float
    statistically_significant_regression: bool
    hard_redline_violations: list[str] = Field(default_factory=list)
    regressed_tasks: list[dict[str, Any]] = Field(default_factory=list)
    improved_tasks: list[dict[str, Any]] = Field(default_factory=list)
    summary_message: str
