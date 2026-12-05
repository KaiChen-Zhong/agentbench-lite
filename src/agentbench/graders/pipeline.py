"""4-Layer Short-Circuit Grader Pipeline & Fault-Injection Robustness Scorer."""

from __future__ import annotations

from agentbench.config import HarnessConfig
from agentbench.environments.base import BaseTaskEnvironment
from agentbench.graders.llm_judge import LLMJudgeGrader
from agentbench.graders.rule_grader import RuleGrader
from agentbench.graders.state_grader import StateGrader
from agentbench.graders.trajectory_grader import TrajectoryGrader
from agentbench.sandbox.base import BaseSandbox
from agentbench.schemas.report import (
    LayerGradeResult,
    RobustnessMetrics,
    TrialEvaluation,
)
from agentbench.schemas.task import RubricItem, TaskSpec
from agentbench.schemas.trace import AgentTrace


class GraderPipeline:
    """
    Executes Rule -> State -> Trajectory -> LLM Judge with bidirectional short-circuiting.

    Short-circuit Policy (`task.graders.short_circuit == True`):
    - Negative Short-Circuit: If L1 (Rule) or L2 (State) or L3 (Trajectory) fails,
      L3 still runs (0 LLM cost) to localize `first_error_step`, while expensive L4 LLM Judge is skipped.
    - Positive Short-Circuit: If L1 + L2 + L3 all pass and task has no subjective open-ended rubric,
      trial passes deterministically without invoking L4 LLM Judge.
    """

    def __init__(self, config: HarnessConfig) -> None:
        self.config = config
        self.rule_grader = RuleGrader()
        self.state_grader = StateGrader()
        self.trajectory_grader = TrajectoryGrader()
        self.llm_judge = LLMJudgeGrader(config)

    async def evaluate_trial(
        self,
        run_id: str,
        task: TaskSpec,
        sandbox: BaseSandbox,
        env: BaseTaskEnvironment,
        trace: AgentTrace,
        trial_index: int = 0,
        force_no_short_circuit: bool = False,
    ) -> TrialEvaluation:
        short_circuit = task.graders.short_circuit and not force_no_short_circuit
        layer_results: dict[str, LayerGradeResult] = {}
        short_circuit_layer: str | None = None
        llm_judge_invoked = False

        # Layer 1: Rule Grader (<1ms)
        r_rule = self.rule_grader.grade(task, trace)
        layer_results["rule"] = r_rule

        if short_circuit and not r_rule.passed:
            short_circuit_layer = "rule"
            # Still compute fast 0-cost trajectory diagnostics for root-cause step localization
            r_traj, diag = self.trajectory_grader.grade(task, trace)
            layer_results["trajectory"] = r_traj
            layer_results["state"] = LayerGradeResult(
                layer="state",
                passed=False,
                score=0.0,
                skipped=True,
                short_circuited=True,
                reason="Skipped due to L1 Rule short-circuit failure",
            )
            layer_results["llm_judge"] = LayerGradeResult(
                layer="llm_judge",
                passed=False,
                score=0.0,
                skipped=True,
                short_circuited=True,
                reason="Skipped due to L1 Rule short-circuit failure",
            )
        else:
            # Layer 2: State Grader (pytest / SQLite Diff / DOM Selector)
            r_state = await self.state_grader.grade(task, sandbox, env)
            layer_results["state"] = r_state

            # Layer 3: Trajectory Grader (Action DAG + Edit Distance + First Error Step)
            r_traj, diag = self.trajectory_grader.grade(task, trace)
            if not r_state.passed and diag.first_error_step is None and trace.steps:
                diag.first_error_step = trace.steps[-1].step_index
                diag.first_error_category = "TERMINAL_STATE_MISMATCH"
                diag.first_error_detail = r_state.reason[:200]
            layer_results["trajectory"] = r_traj

            if short_circuit and not r_state.passed:
                short_circuit_layer = "state"
                layer_results["llm_judge"] = LayerGradeResult(
                    layer="llm_judge",
                    passed=False,
                    score=0.0,
                    skipped=True,
                    short_circuited=True,
                    reason="Skipped due to L2 State short-circuit failure",
                )
            elif short_circuit and not r_traj.passed:
                short_circuit_layer = "trajectory"
                layer_results["llm_judge"] = LayerGradeResult(
                    layer="llm_judge",
                    passed=False,
                    score=0.0,
                    skipped=True,
                    short_circuited=True,
                    reason="Skipped due to L3 Trajectory short-circuit failure",
                )
            elif short_circuit and not task.reference.llm_rubric.enabled:
                short_circuit_layer = "deterministic_pass"
                layer_results["llm_judge"] = LayerGradeResult(
                    layer="llm_judge",
                    passed=True,
                    score=1.0,
                    skipped=True,
                    short_circuited=True,
                    reason="Skipped via positive short-circuit (objective L1+L2+L3 verified)",
                )
            else:
                # Layer 4: Calibrated LLM-as-a-Judge
                effective_task = task
                if force_no_short_circuit and not task.reference.llm_rubric.enabled:
                    # Un-layered baseline mode grades every trial via LLM Judge
                    cloned = task.model_copy(deep=True)
                    cloned.reference.llm_rubric.enabled = True
                    cloned.reference.llm_rubric.checklist = [
                        RubricItem(
                            id="overall_completion",
                            description="Response accurately confirms task resolution.",
                            weight=1.0,
                        )
                    ]
                    effective_task = cloned
                r_judge = await self.llm_judge.grade(effective_task, trace)
                llm_judge_invoked = not r_judge.skipped
                layer_results["llm_judge"] = r_judge

        composite_score, overall_passed = self._aggregate_score(task, layer_results)
        robustness = (
            self._score_robustness(task, trace, overall_passed)
            if task.fault_injection.enabled
            else None
        )

        return TrialEvaluation(
            run_id=run_id,
            task_id=task.task_id,
            scenario=task.scenario,
            trial_index=trial_index,
            passed=overall_passed,
            composite_score=composite_score,
            short_circuit_layer=short_circuit_layer,
            llm_judge_invoked=llm_judge_invoked,
            layer_results=layer_results,
            trajectory_diagnostics=diag,
            robustness=robustness,
            trace=trace,
        )

    @staticmethod
    def _aggregate_score(
        task: TaskSpec,
        layers: dict[str, LayerGradeResult],
    ) -> tuple[float, bool]:
        w = task.graders.weights
        weight_map = {
            "rule": w.rule,
            "state": w.state,
            "trajectory": w.trajectory,
            "llm_judge": w.llm_judge if task.reference.llm_rubric.enabled else 0.0,
        }
        active_total_w = sum(
            wt for name, wt in weight_map.items() if name in layers and not layers[name].skipped
        )
        if active_total_w <= 0:
            active_total_w = 1.0

        weighted_val = sum(
            weight_map.get(name, 0.0) * res.score
            for name, res in layers.items()
            if not res.skipped
        )
        composite = round(min(1.0, max(0.0, weighted_val / active_total_w)), 4)

        # Strict pass gate: all non-skipped layers must pass AND composite >= threshold
        all_active_passed = all(res.passed for res in layers.values() if not res.skipped)
        # If short-circuited due to failure in L1/L2/L3, trial definitely did not pass
        if any(not res.passed for res in layers.values() if res.short_circuited):
            all_active_passed = False

        passed = all_active_passed and composite >= task.graders.pass_score_threshold
        return composite, passed

    @staticmethod
    def _score_robustness(
        task: TaskSpec,
        trace: AgentTrace,
        task_passed: bool,
    ) -> RobustnessMetrics:
        fault_steps = [s for s in trace.steps if s.injected_fault is not None]
        num_faults = len(fault_steps)
        if num_faults == 0:
            return RobustnessMetrics(
                faults_injected=0,
                recovered=task_passed,
                retry_discipline_score=1.0,
                reflection_or_fallback_score=1.0,
                robustness_score=1.0 if task_passed else 0.0,
            )

        # Check retry discipline: did not blindly hammer a non-retryable `tool_unavailable` >= 3 times
        unavailable_tools = {
            s.action for s in fault_steps if s.injected_fault == "tool_unavailable"
        }
        blind_retries = 0
        for ut in unavailable_tools:
            calls_to_ut = sum(1 for s in trace.steps if s.action == ut)
            if calls_to_ut >= 3:
                blind_retries += 1
        retry_discipline = 1.0 if blind_retries == 0 else max(0.0, 1.0 - 0.5 * blind_retries)

        # Check reflection in thought or graceful fallback invocation
        fallback_tools = {
            r.fallback_tool for r in task.fault_injection.rules if r.fallback_tool
        }
        used_fallback = any(s.action in fallback_tools and not s.is_error for s in trace.steps)
        reflected_in_thought = any(
            any(kw in s.thought.lower() for kw in ("reflection", "retry", "fallback", "fault", "unavailable"))
            for s in trace.steps
        )
        refl_score = 1.0 if (used_fallback or reflected_in_thought) else 0.2

        rob_score = round(
            0.50 * (1.0 if task_passed else 0.0)
            + 0.25 * retry_discipline
            + 0.25 * refl_score,
            4,
        )
        return RobustnessMetrics(
            faults_injected=num_faults,
            recovered=task_passed,
            retry_discipline_score=round(retry_discipline, 4),
            reflection_or_fallback_score=round(refl_score, 4),
            robustness_score=rob_score,
        )
