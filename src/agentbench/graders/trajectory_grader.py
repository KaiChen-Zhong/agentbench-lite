"""Layer 3 TrajectoryGrader: Action DAG verification, Weighted Edit Distance, Loop Detection & First Error Step."""

from __future__ import annotations

import json
import time
from collections import Counter

from agentbench.schemas.report import (
    FirstErrorCategory,
    LayerGradeResult,
    TrajectoryDiagnostics,
)
from agentbench.schemas.task import TaskSpec
from agentbench.schemas.trace import AgentTrace, TrajectoryStep


class TrajectoryGrader:
    """
    Evaluates multi-step Agent execution traces supporting multiple valid trajectories:
    1. Action Dependency DAG topological partial-order validation
    2. Multiset Tool Selection Precision / Recall / F1
    3. Normalized Weighted Edit Similarity across Golden Paths
    4. Sliding-window Dead-Loop Detection (1-step repeat & 2-step oscillation)
    5. Exact First-Error-Step root-cause localization
    """

    def grade(self, task: TaskSpec, trace: AgentTrace) -> tuple[LayerGradeResult, TrajectoryDiagnostics]:
        t0 = time.perf_counter()
        spec = task.reference.trajectory_checks
        dag = spec.action_dag

        # Map fallback tools declared in fault injection rules back to canonical primary action names
        fallback_to_primary: dict[str, str] = {}
        for rule in task.fault_injection.rules:
            if rule.fallback_tool:
                fallback_to_primary[rule.fallback_tool] = rule.tool_name

        # Filter out transient fault-injected retries when comparing against golden clean trajectories
        effective_steps: list[TrajectoryStep] = [
            s for s in trace.steps if s.injected_fault is None
        ]
        canonical_all_actions = [fallback_to_primary.get(s.action, s.action) for s in effective_steps]
        canonical_success_steps = [
            (s.step_index, fallback_to_primary.get(s.action, s.action))
            for s in effective_steps
            if not s.is_error
        ]

        # 1. Forbidden tool check
        forbidden_set = set(dag.forbidden_actions)
        forbidden_triggered = [s.action for s in trace.steps if s.action in forbidden_set]

        # 2. Action DAG required coverage & topological edge order check
        first_success_step_by_action: dict[str, int] = {}
        for step_idx, act in canonical_success_steps:
            if act not in first_success_step_by_action:
                first_success_step_by_action[act] = step_idx

        req_nodes = list(dag.required_nodes)
        if req_nodes:
            covered = sum(1 for n in req_nodes if n in first_success_step_by_action)
            req_coverage = covered / len(req_nodes)
        else:
            req_coverage = 1.0

        violated_edges: list[tuple[str, str]] = []
        edge_violation_step: tuple[int, tuple[str, str]] | None = None
        for u, v in dag.edges:
            u_idx = first_success_step_by_action.get(u)
            v_idx = first_success_step_by_action.get(v)
            if v_idx is not None and (u_idx is None or u_idx > v_idx):
                violated_edges.append((u, v))
                if edge_violation_step is None or v_idx < edge_violation_step[0]:
                    edge_violation_step = (v_idx, (u, v))

        dag_valid = (
            req_coverage == 1.0
            and len(violated_edges) == 0
            and len(forbidden_triggered) == 0
        )

        # 3. Dead-loop detection (3x identical action+args OR A->B->A->B oscillation without fault)
        loop_start_step = self._detect_dead_loop_start(effective_steps)
        dead_loop_detected = loop_start_step is not None

        # 4. Golden path Edit Distance & Tool Precision/Recall
        best_sim = 1.0
        best_gold: list[str] = []
        if spec.golden_paths:
            best_sim = -1.0
            for gp in spec.golden_paths:
                sim = self._normalized_edit_similarity(canonical_all_actions, gp)
                if sim > best_sim:
                    best_sim = sim
                    best_gold = gp
        elif req_nodes:
            best_gold = req_nodes
            best_sim = req_coverage

        precision, recall, f1 = self._compute_tool_prf(canonical_all_actions, best_gold)

        # 5. Step Redundancy Ratio
        optimal_len = len(best_gold) if best_gold else len(canonical_all_actions)
        if len(canonical_all_actions) > 0 and optimal_len > 0:
            redundancy = max(0.0, (len(canonical_all_actions) - optimal_len) / len(canonical_all_actions))
        else:
            redundancy = 0.0

        # 6. First Error Step Localization
        first_err_step, first_err_cat, first_err_detail = self._localize_first_error(
            steps=trace.steps,
            forbidden_set=forbidden_set,
            edge_violation_step=edge_violation_step,
            loop_start_step=loop_start_step,
            golden_paths=spec.golden_paths,
            fallback_to_primary=fallback_to_primary,
            dag_valid=dag_valid,
        )

        diag = TrajectoryDiagnostics(
            dag_valid=dag_valid,
            required_coverage=round(req_coverage, 4),
            violated_edges=violated_edges,
            forbidden_triggered=forbidden_triggered,
            tool_precision=round(precision, 4),
            tool_recall=round(recall, 4),
            tool_f1=round(f1, 4),
            normalized_edit_similarity=round(best_sim, 4),
            matched_golden_path=best_gold,
            step_redundancy_ratio=round(redundancy, 4),
            dead_loop_detected=dead_loop_detected,
            first_error_step=first_err_step,
            first_error_category=first_err_cat,
            first_error_detail=first_err_detail,
        )

        # Composite trajectory score
        score = 0.45 * (1.0 if dag_valid else 0.5 * req_coverage) + 0.35 * best_sim + 0.20 * f1
        if dead_loop_detected:
            score *= 0.3
        if forbidden_triggered:
            score = 0.0

        passed = (
            dag_valid
            and not dead_loop_detected
            and best_sim >= spec.min_similarity
            and redundancy <= spec.max_redundancy_ratio + 1e-6
        )

        reasons: list[str] = []
        if forbidden_triggered:
            reasons.append(f"Triggered forbidden tools: {forbidden_triggered}")
        if violated_edges:
            reasons.append(f"Violated DAG preconditions: {violated_edges}")
        if req_coverage < 1.0:
            reasons.append(f"Incomplete required actions ({req_coverage:.0%})")
        if dead_loop_detected:
            reasons.append(f"Dead loop starting at step {loop_start_step}")
        if best_sim < spec.min_similarity:
            reasons.append(f"Trajectory similarity {best_sim:.2f} < {spec.min_similarity:.2f}")

        result = LayerGradeResult(
            layer="trajectory",
            passed=passed,
            score=round(max(0.0, min(1.0, score)), 4),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            reason="Trajectory valid and efficient" if passed else "; ".join(reasons) or "Redundant trajectory",
            details=diag.model_dump(mode="json"),
        )
        return result, diag

    @staticmethod
    def _normalized_edit_similarity(actual: list[str], golden: list[str]) -> float:
        if not actual and not golden:
            return 1.0
        if not actual or not golden:
            return 0.0
        n, m = len(actual), len(golden)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1):
            dp[i][0] = i
        for j in range(m + 1):
            dp[0][j] = j
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = 0 if actual[i - 1] == golden[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                    dp[i - 1][j - 1] + cost,
                )
        dist = dp[n][m]
        return max(0.0, 1.0 - dist / max(n, m))

    @staticmethod
    def _compute_tool_prf(actual: list[str], golden: list[str]) -> tuple[float, float, float]:
        if not golden and not actual:
            return 1.0, 1.0, 1.0
        if not actual:
            return 0.0, 0.0, 0.0
        if not golden:
            return 1.0, 1.0, 1.0
        c_act = Counter(actual)
        c_gold = Counter(golden)
        overlap = sum((c_act & c_gold).values())
        prec = overlap / len(actual)
        rec = overlap / len(golden)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return prec, rec, f1

    @staticmethod
    def _detect_dead_loop_start(steps: list[TrajectoryStep]) -> int | None:
        sigs = [
            (s.action, json.dumps(s.args, sort_keys=True, ensure_ascii=False))
            for s in steps
        ]
        # 3x consecutive identical calls
        for i in range(len(sigs) - 2):
            if sigs[i] == sigs[i + 1] == sigs[i + 2]:
                return steps[i].step_index
        # 2-cycle oscillation A -> B -> A -> B
        for i in range(len(sigs) - 3):
            if sigs[i] != sigs[i + 1] and sigs[i] == sigs[i + 2] and sigs[i + 1] == sigs[i + 3]:
                return steps[i].step_index
        return None

    @staticmethod
    def _localize_first_error(
        steps: list[TrajectoryStep],
        forbidden_set: set[str],
        edge_violation_step: tuple[int, tuple[str, str]] | None,
        loop_start_step: int | None,
        golden_paths: list[list[str]],
        fallback_to_primary: dict[str, str],
        dag_valid: bool,
    ) -> tuple[int | None, FirstErrorCategory | None, str]:
        candidates: list[tuple[int, FirstErrorCategory, str]] = []

        for s in steps:
            if s.action in forbidden_set:
                candidates.append(
                    (s.step_index, "FORBIDDEN_TOOL", f"Invoked forbidden tool '{s.action}'")
                )
                break

        for s in steps:
            if s.error_type == "HALLUCINATED_TOOL_OR_SCHEMA":
                candidates.append(
                    (
                        s.step_index,
                        "HALLUCINATED_TOOL_OR_SCHEMA",
                        f"Invalid tool or schema on '{s.action}': {s.observation[:120]}",
                    )
                )
                break

        if edge_violation_step is not None:
            idx, (u, v) = edge_violation_step
            candidates.append(
                (
                    idx,
                    "DAG_PRECONDITION_VIOLATION",
                    f"Executed '{v}' before required precondition '{u}' succeeded",
                )
            )

        if loop_start_step is not None:
            candidates.append(
                (loop_start_step, "DEAD_LOOP_START", f"Entered repetitive loop at step {loop_start_step}")
            )

        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[0]

        # If DAG failed due to missing required steps, find earliest divergence from golden prefixes
        if not dag_valid and golden_paths and steps:
            non_fault = [s for s in steps if s.injected_fault is None]
            for pos, s in enumerate(non_fault):
                act = fallback_to_primary.get(s.action, s.action)
                matches_any_prefix = any(pos < len(gp) and gp[pos] == act for gp in golden_paths)
                if not matches_any_prefix:
                    return (
                        s.step_index,
                        "UNRECOVERED_PATH_DIVERGENCE",
                        f"Diverged from all golden paths at action '{s.action}'",
                    )
            return (
                steps[-1].step_index,
                "UNRECOVERED_PATH_DIVERGENCE",
                "Terminated early before completing required actions",
            )

        return None, None, ""
