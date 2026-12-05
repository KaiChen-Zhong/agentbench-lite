"""Layer 1 RuleGrader: Sub-millisecond regex, JSON Schema, termination & token budget checks."""

from __future__ import annotations

import json
import re
import time

import jsonschema

from agentbench.schemas.report import LayerGradeResult
from agentbench.schemas.task import TaskSpec
from agentbench.schemas.trace import AgentTrace


class RuleGrader:
    """Evaluates deterministic output constraints and resource budgets."""

    def grade(self, task: TaskSpec, trace: AgentTrace) -> LayerGradeResult:
        t0 = time.perf_counter()
        checks = task.reference.rule_checks
        quota = task.environment.resources
        failures: list[str] = []

        if trace.terminated_reason in ("timeout", "budget_exceeded", "runtime_error"):
            failures.append(f"Abnormal termination: {trace.terminated_reason}")

        if trace.total_tokens > quota.max_tokens:
            failures.append(f"Token budget exceeded: {trace.total_tokens} > {quota.max_tokens}")

        if trace.estimated_cost_usd > quota.max_cost_usd:
            failures.append(
                f"Cost budget exceeded: ${trace.estimated_cost_usd:.4f} > ${quota.max_cost_usd:.4f}"
            )

        answer = (trace.final_answer or "").strip()
        if checks.non_empty_response and not answer:
            failures.append("Final response is empty")

        for pattern in checks.must_contain_regex:
            if not re.search(pattern, answer, flags=re.MULTILINE):
                failures.append(f"Missing required pattern: /{pattern}/")

        for pattern in checks.forbidden_regex:
            if re.search(pattern, answer, flags=re.MULTILINE):
                failures.append(f"Matched forbidden pattern: /{pattern}/")

        if checks.output_json_schema is not None:
            try:
                parsed = json.loads(answer)
                jsonschema.validate(instance=parsed, schema=checks.output_json_schema)
            except Exception as exc:
                failures.append(f"Output JSON Schema check failed: {exc}")

        total_checks = (
            1
            + len(checks.must_contain_regex)
            + len(checks.forbidden_regex)
            + (1 if checks.output_json_schema else 0)
        )
        passed = len(failures) == 0
        score = 1.0 if passed else max(0.0, 1.0 - len(failures) / max(1, total_checks))

        return LayerGradeResult(
            layer="rule",
            passed=passed,
            score=round(score, 4),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            reason="All rule checks passed" if passed else "; ".join(failures),
            details={"failures": failures},
        )
