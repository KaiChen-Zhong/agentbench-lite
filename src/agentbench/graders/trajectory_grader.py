"""Layer 3 TrajectoryGrader: Action DAG, Parameter-Weighted Edit Distance, Loop Detection & First Error Step."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from typing import Any

from agentbench.schemas.report import (
    FirstErrorCategory,
    LayerGradeResult,
    TrajectoryDiagnostics,
)
from agentbench.schemas.task import GoldenStepSpec, TaskSpec
from agentbench.schemas.trace import AgentTrace, TrajectoryStep


class TrajectoryGrader:
    """
    Evaluates multi-step Agent execution traces supporting multiple valid trajectories:
    1. Action Dependency DAG topological partial-order validation
    2. Multiset Tool Selection Precision / Recall / F1
    3. Parameter-Aware Normalized Weighted Edit Similarity across Golden Paths
       (cost = 0.0 exact action+args; cost <= 0.4 same action with key_args mismatch; cost = 1.0 different action)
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
        canonical_actual_pairs: list[tuple[str, dict[str, Any]]] = [
            (fallback_to_primary.get(s.action, s.action), s.args) for s in effective_steps
        ]
        canonical_all_actions = [act for act, _ in canonical_actual_pairs]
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

        # 4. Golden path Parameter-Weighted Edit Distance & Tool Precision/Recall
        normalized_golden_paths = [self._normalize_golden_path(gp) for gp in spec.golden_paths]
        # Auto-enrich string-only golden paths with oracle_plan key_args when exact action list matches
        if normalized_golden_paths and task.reference.oracle_plan:
            normalized_golden_paths = self._enrich_with_oracle_args(
                normalized_golden_paths, task.reference.oracle_plan
            )

        best_sim = 1.0
        best_gold_names: list[str] = []
        best_param_acc = 1.0

        if normalized_golden_paths:
            best_sim = -1.0
            for gp in normalized_golden_paths:
                sim, p_acc = self._weighted_edit_similarity(canonical_actual_pairs, gp)
                if sim > best_sim:
                    best_sim = sim
                    best_gold_names = [g.action for g in gp]
                    best_param_acc = p_acc
        elif req_nodes:
            best_gold_names = req_nodes
            best_sim = req_coverage

        precision, recall, f1 = self._compute_tool_prf(canonical_all_actions, best_gold_names)

        # 5. Step Redundancy Ratio
        optimal_len = len(best_gold_names) if best_gold_names else len(canonical_all_actions)
        if len(canonical_all_actions) > 0 and optimal_len > 0:
            redundancy = max(0.0, (len(canonical_all_actions) - optimal_len) / len(canonical_all_actions))
        else:
            redundancy = 0.0

        # 6. First Error Step Localization
        string_golden_paths = [[g.action for g in gp] for gp in normalized_golden_paths]
        first_err_step, first_err_cat, first_err_detail = self._localize_first_error(
            steps=trace.steps,
            forbidden_set=forbidden_set,
            edge_violation_step=edge_violation_step,
            loop_start_step=loop_start_step,
            golden_paths=string_golden_paths,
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
            param_accuracy=round(best_param_acc, 4),
            normalized_edit_similarity=round(best_sim, 4),
            matched_golden_path=best_gold_names,
            step_redundancy_ratio=round(redundancy, 4),
            dead_loop_detected=dead_loop_detected,
            first_error_step=first_err_step,
            first_error_category=first_err_cat,
            first_error_detail=first_err_detail,
        )

        # Composite trajectory score integrating DAG, Weighted Edit Similarity, Tool F1, and Param Accuracy
        score = (
            0.40 * (1.0 if dag_valid else 0.5 * req_coverage)
            + 0.30 * best_sim
            + 0.15 * f1
            + 0.15 * best_param_acc
        )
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
            reasons.append(f"Weighted trajectory similarity {best_sim:.2f} < {spec.min_similarity:.2f}")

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
    def _normalize_golden_path(gp: list[str | GoldenStepSpec]) -> list[GoldenStepSpec]:
        out: list[GoldenStepSpec] = []
        for item in gp:
            if isinstance(item, GoldenStepSpec):
                out.append(item)
            elif isinstance(item, dict):
                out.append(GoldenStepSpec.model_validate(item))
            else:
                out.append(GoldenStepSpec(action=str(item), key_args={}))
        return out

    @staticmethod
    def _enrich_with_oracle_args(
        paths: list[list[GoldenStepSpec]],
        oracle_plan: list[dict[str, Any]],
    ) -> list[list[GoldenStepSpec]]:
        """Populate missing key_args on string-only golden paths using unique action args from oracle_plan."""
        # Map action -> args only if the action appears with a single unambiguous arg dict in oracle_plan
        oracle_by_action: dict[str, list[dict[str, Any]]] = {}
        for step in oracle_plan:
            act = str(step.get("action", ""))
            args = dict(step.get("args", {}))
            if act and args:
                oracle_by_action.setdefault(act, []).append(args)

        enriched: list[list[GoldenStepSpec]] = []
        for path in paths:
            new_path: list[GoldenStepSpec] = []
            for g in path:
                if g.key_args:
                    new_path.append(g)
                elif g.action in oracle_by_action and len(oracle_by_action[g.action]) == 1:
                    # Only enforce key identifiers/amounts/paths, skip verbose free-text fields
                    raw_args = oracle_by_action[g.action][0]
                    filtered = {
                        k: v
                        for k, v in raw_args.items()
                        if k in ("order_id", "user_id", "sku", "quantity", "amount", "path", "url", "selector", "priority")
                    }
                    new_path.append(GoldenStepSpec(action=g.action, key_args=filtered))
                else:
                    new_path.append(g)
            enriched.append(new_path)
        return enriched

    @classmethod
    def _step_substitution_cost(
        cls,
        actual_action: str,
        actual_args: dict[str, Any],
        golden: GoldenStepSpec,
    ) -> tuple[float, float]:
        """
        Compute weighted substitution cost in [0.0, 1.0] and argument match ratio in [0.0, 1.0].
        - Different action name -> cost = 1.0, param_match = 0.0
        - Same action name, no key_args constraint -> cost = 0.0, param_match = 1.0
        - Same action name, with key_args -> cost = 0.4 * (1 - matched_keys / total_keys)
        """
        if actual_action != golden.action:
            return 1.0, 0.0
        if not golden.key_args:
            return 0.0, 1.0
        matched = 0
        for k, exp_v in golden.key_args.items():
            if k not in actual_args:
                continue
            act_v = actual_args[k]
            if isinstance(exp_v, (int, float)) and isinstance(act_v, (int, float)):
                if math.isclose(float(act_v), float(exp_v), abs_tol=1e-3):
                    matched += 1
            elif str(act_v) == str(exp_v):
                matched += 1
        param_match = matched / len(golden.key_args)
        cost = 0.4 * (1.0 - param_match)
        return cost, param_match

    @classmethod
    def _weighted_edit_similarity(
        cls,
        actual: list[tuple[str, dict[str, Any]]],
        golden: list[GoldenStepSpec],
    ) -> tuple[float, float]:
        if not actual and not golden:
            return 1.0, 1.0
        if not actual or not golden:
            return 0.0, 0.0

        n, m = len(actual), len(golden)
        dp: list[list[float]] = [[0.0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1):
            dp[i][0] = float(i)
        for j in range(m + 1):
            dp[0][j] = float(j)

        for i in range(1, n + 1):
            act_name, act_args = actual[i - 1]
            for j in range(1, m + 1):
                sub_cost, _ = cls._step_substitution_cost(act_name, act_args, golden[j - 1])
                dp[i][j] = min(
                    dp[i - 1][j] + 1.0,
                    dp[i][j - 1] + 1.0,
                    dp[i - 1][j - 1] + sub_cost,
                )

        # Backtrack to compute parameter accuracy over aligned same-tool steps
        i, j = n, m
        param_ratios: list[float] = []
        while i > 0 and j > 0:
            act_name, act_args = actual[i - 1]
            sub_cost, p_match = cls._step_substitution_cost(act_name, act_args, golden[j - 1])
            if math.isclose(dp[i][j], dp[i - 1][j - 1] + sub_cost, abs_tol=1e-6):
                if act_name == golden[j - 1].action and golden[j - 1].key_args:
                    param_ratios.append(p_match)
                i -= 1
                j -= 1
            elif math.isclose(dp[i][j], dp[i - 1][j] + 1.0, abs_tol=1e-6):
                i -= 1
            else:
                j -= 1

        dist = dp[n][m]
        sim = max(0.0, 1.0 - dist / max(n, m))
        param_acc = (sum(param_ratios) / len(param_ratios)) if param_ratios else 1.0
        return sim, param_acc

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
