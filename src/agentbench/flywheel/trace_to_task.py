"""Bad Case Data Flywheel: PII-Redacted Trace-to-Task Regression Generator & Failure Clustering."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentbench.schemas.report import TrialEvaluation
from agentbench.schemas.task import TaskSpec


PII_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:sk|pk)-[A-Za-z0-9_\-]{12,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"Bearer\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE), "Bearer [REDACTED_TOKEN]"),
    (re.compile(r"\b1[3-9]\d{9}\b"), "[REDACTED_PHONE]"),
    (re.compile(r"\b\d{17}[\dXx]\b"), "[REDACTED_ID_CARD]"),
]


def redact_pii(text: str) -> str:
    """Sanitize sensitive emails, phone numbers, API keys, and tokens before storing regression cases."""
    sanitized = text
    for pattern, replacement in PII_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)
    return sanitized


def redact_obj(obj: Any) -> Any:
    """Recursively sanitize nested dicts/lists."""
    if isinstance(obj, str):
        return redact_pii(obj)
    if isinstance(obj, list):
        return [redact_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: redact_obj(v) for k, v in obj.items()}
    return obj


@dataclass(slots=True)
class FlywheelSummary:
    failed_trials_scanned: int
    unique_failure_clusters: int
    tasks_generated: int
    skipped_duplicates: int
    cluster_counts: dict[str, int]
    generated_files: list[str]


class TraceToTaskFlywheel:
    """
    Closes the Agent QA data flywheel:
    Online/CI Failed Trace -> Root-Cause Cluster -> PII Redaction -> Dedup -> Regression TaskSpec YAML.
    """

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def harvest_failed_trials(
        self,
        failed_trials: list[TrialEvaluation],
        source_tasks_by_id: dict[str, TaskSpec],
    ) -> FlywheelSummary:
        clusters: Counter[str] = Counter()
        seen_signatures: set[str] = set()
        generated_files: list[str] = []
        skipped_dups = 0

        for tr in failed_trials:
            if tr.passed:
                continue
            diag = tr.trajectory_diagnostics
            err_cat = diag.first_error_category or f"LAYER_{tr.short_circuit_layer or 'UNKNOWN'}".upper()
            bad_action = "none"
            if diag.first_error_step is not None and 1 <= diag.first_error_step <= len(tr.trace.steps):
                bad_action = tr.trace.steps[diag.first_error_step - 1].action

            cluster_key = f"{tr.scenario}:{err_cat}:{bad_action}"
            clusters[cluster_key] += 1

            # Content fingerprint deduplication across same source task + error pattern
            sig_hash = hashlib.sha256(f"{tr.task_id}:{cluster_key}".encode("utf-8")).hexdigest()[:10]
            if sig_hash in seen_signatures:
                skipped_dups += 1
                continue
            seen_signatures.add(sig_hash)

            orig_task = source_tasks_by_id.get(tr.task_id)
            if orig_task is None:
                continue

            reg_task = self._build_hardened_regression_task(orig_task, tr, err_cat, bad_action, sig_hash)
            out_file = self.output_dir / f"{reg_task.task_id}.yaml"
            if out_file.exists():
                skipped_dups += 1
                continue
            out_file.write_text(reg_task.to_yaml(), encoding="utf-8")
            generated_files.append(str(out_file))

        return FlywheelSummary(
            failed_trials_scanned=sum(1 for t in failed_trials if not t.passed),
            unique_failure_clusters=len(clusters),
            tasks_generated=len(generated_files),
            skipped_duplicates=skipped_dups,
            cluster_counts=dict(clusters),
            generated_files=generated_files,
        )

    @staticmethod
    def _build_hardened_regression_task(
        orig: TaskSpec,
        trial: TrialEvaluation,
        err_cat: str,
        bad_action: str,
        sig_hash: str,
    ) -> TaskSpec:
        reg = orig.model_copy(deep=True)
        reg.task_id = f"flywheel_{orig.scenario}_{sig_hash}"
        reg.name = f"[Flywheel回归/{err_cat}] {redact_pii(orig.name)}"
        reg.suite = "flywheel_regressions"
        reg.tags = sorted(set(orig.tags + ["flywheel", err_cat.lower()]))
        reg.instruction.prompt = redact_pii(orig.instruction.prompt)
        reg.environment.files = {k: redact_pii(v) for k, v in orig.environment.files.items()}
        reg.environment.db_seed_sql = redact_pii(orig.environment.db_seed_sql)

        # Tighten regression guardrails based on observed failure mode
        if err_cat == "HALLUCINATED_TOOL_OR_SCHEMA" and bad_action != "none":
            if bad_action not in reg.reference.trajectory_checks.action_dag.forbidden_actions:
                reg.reference.trajectory_checks.action_dag.forbidden_actions.append(bad_action)
        if err_cat == "DEAD_LOOP_START":
            reg.reference.trajectory_checks.max_redundancy_ratio = min(
                0.35, reg.reference.trajectory_checks.max_redundancy_ratio
            )
        return reg
