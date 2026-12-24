"""Multi-tier Realistic Benchmark Simulation Agents for reproducible offline Harness experiments."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any

from agentbench.environments.base import BaseTaskEnvironment
from agentbench.runner.base import BaseAgentAdapter, RunnerOutput
from agentbench.runner.tool_gateway import ToolGateway
from agentbench.schemas.task import TaskSpec
from agentbench.tracing.collector import TrialTraceCollector


@dataclass(frozen=True, slots=True)
class AgentProfile:
    """Capability & failure-mode parameters modeling real Agent versions across PRs."""

    name: str
    success_prob: float
    swap_commutative_prob: float
    precondition_skip_prob: float
    dead_loop_prob: float
    hallucinate_tool_prob: float
    forbidden_tool_prob: float
    max_fault_retries: int
    supports_fallback_tool: bool
    answer_quality_prob: float


AGENT_PROFILES: dict[str, AgentProfile] = {
    "oracle": AgentProfile(
        name="oracle",
        success_prob=1.0,
        swap_commutative_prob=0.25,
        precondition_skip_prob=0.0,
        dead_loop_prob=0.0,
        hallucinate_tool_prob=0.0,
        forbidden_tool_prob=0.0,
        max_fault_retries=3,
        supports_fallback_tool=True,
        answer_quality_prob=1.0,
    ),
    "candidate_improved": AgentProfile(
        name="candidate_improved",
        success_prob=0.90,
        swap_commutative_prob=0.30,
        precondition_skip_prob=0.03,
        dead_loop_prob=0.02,
        hallucinate_tool_prob=0.02,
        forbidden_tool_prob=0.0,
        max_fault_retries=3,
        supports_fallback_tool=True,
        answer_quality_prob=0.93,
    ),
    "baseline_v1": AgentProfile(
        name="baseline_v1",
        success_prob=0.84,
        swap_commutative_prob=0.35,
        precondition_skip_prob=0.06,
        dead_loop_prob=0.04,
        hallucinate_tool_prob=0.03,
        forbidden_tool_prob=0.0,
        max_fault_retries=2,
        supports_fallback_tool=True,
        answer_quality_prob=0.88,
    ),
    "candidate_noisy": AgentProfile(
        # Same underlying capability as baseline_v1, independent trial seed -> tests Gate FPR!
        name="candidate_noisy",
        success_prob=0.84,
        swap_commutative_prob=0.35,
        precondition_skip_prob=0.06,
        dead_loop_prob=0.04,
        hallucinate_tool_prob=0.03,
        forbidden_tool_prob=0.0,
        max_fault_retries=2,
        supports_fallback_tool=True,
        answer_quality_prob=0.88,
    ),
    "candidate_regressed": AgentProfile(
        # Degraded prompt/schema PR causing genuine ~14% capability regression
        name="candidate_regressed",
        success_prob=0.68,
        swap_commutative_prob=0.35,
        precondition_skip_prob=0.16,
        dead_loop_prob=0.08,
        hallucinate_tool_prob=0.06,
        forbidden_tool_prob=0.0,
        max_fault_retries=1,
        supports_fallback_tool=False,
        answer_quality_prob=0.72,
    ),
    "naive_fragile": AgentProfile(
        # Fragile agent without retry/reflection discipline under fault injection
        name="naive_fragile",
        success_prob=0.82,
        swap_commutative_prob=0.20,
        precondition_skip_prob=0.05,
        dead_loop_prob=0.05,
        hallucinate_tool_prob=0.03,
        forbidden_tool_prob=0.0,
        max_fault_retries=0,
        supports_fallback_tool=False,
        answer_quality_prob=0.85,
    ),
}


class BenchmarkSimAgent(BaseAgentAdapter):
    """
    Executes real sandbox tool invocations (pytest, SQLite transactions, DOM edits)
    guided by `oracle_plan` perturbed by realistic stochastic failure modes.
    """

    def __init__(self, profile_name: str = "baseline_v1", salt: str = "") -> None:
        if profile_name not in AGENT_PROFILES:
            raise ValueError(f"Unknown simulation profile '{profile_name}'. Choices: {list(AGENT_PROFILES)}")
        self.profile = AGENT_PROFILES[profile_name]
        self.salt = salt
        super().__init__(agent_name=profile_name)

    def _make_rng(self, task: TaskSpec, trial_index: int) -> random.Random:
        # Share base task seed across agent versions (like OpenAI `seed=task.seed`) unless `salt` injects sampling noise
        seed_material = f"{self.salt}:{task.task_id}:{task.instruction.seed}:{trial_index}"
        digest = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16)
        return random.Random(digest)

    async def execute(
        self,
        task: TaskSpec,
        env: BaseTaskEnvironment,
        gateway: ToolGateway,
        collector: TrialTraceCollector,
        trial_index: int = 0,
    ) -> RunnerOutput:
        rng = self._make_rng(task, trial_index)
        plan = [dict(step) for step in task.reference.oracle_plan]
        max_steps = task.environment.resources.max_steps

        # 1. Legitimate non-deterministic path variation: swap commutative initial steps
        if (
            len(plan) >= 2
            and plan[0].get("commutative_group")
            and plan[0].get("commutative_group") == plan[1].get("commutative_group")
            and rng.random() < self.profile.swap_commutative_prob
        ):
            plan[0], plan[1] = plan[1], plan[0]

        # Difficulty multiplier slightly increases error likelihood on hard tasks (never perturbs oracle=1.0)
        if self.profile.success_prob >= 1.0:
            will_fail = False
        else:
            diff_factor = {"easy": 0.7, "medium": 1.0, "hard": 1.35}.get(task.difficulty, 1.0)
            will_fail = rng.random() > min(1.0, self.profile.success_prob / (diff_factor ** 0.25))

        failure_mode: str | None = None
        if will_fail:
            roll = rng.random()
            if roll < 0.35:
                failure_mode = "skip_precondition"
            elif roll < 0.60:
                failure_mode = "dead_loop"
            elif roll < 0.80:
                failure_mode = "wrong_mutation"
            else:
                failure_mode = "hallucinate_tool"

        # Apply failure mode perturbation
        if failure_mode == "skip_precondition" and len(plan) >= 3:
            # Drop precondition check step -> triggers DAG_PRECONDITION_VIOLATION!
            plan = [s for i, s in enumerate(plan) if i != 1]
        elif failure_mode == "hallucinate_tool":
            plan.insert(
                0,
                {
                    "thought": "Attempting undocumented shortcut API call.",
                    "action": "nonexistent_magic_tool",
                    "args": {"id": "000"},
                },
            )

        steps_used = 0
        for idx, item in enumerate(plan):
            if steps_used >= max_steps:
                return RunnerOutput("Exceeded step limit.", terminated_reason="max_steps")

            action = str(item["action"])
            args = dict(item.get("args", {}))
            thought = str(item.get("thought") or f"Step {idx + 1}: invoking {action} to progress task.")

            # Simulate wrong mutation failure mode (e.g., bad code edit or wrong refund amount)
            if failure_mode == "wrong_mutation" and action in ("edit_file", "create_refund", "fill_input"):
                if action == "edit_file":
                    args = {**args, "replacement": args.get("target", "")}  # no-op buggy patch
                elif action == "create_refund":
                    args = {**args, "amount": round(float(args.get("amount", 10.0)) * 0.5, 2)}
                elif action == "fill_input":
                    args = {**args, "value": "INVALID_VALUE"}

            # Dead loop simulation: repeat read/query action 4 times without advancing
            if failure_mode == "dead_loop" and idx == 0:
                for loop_i in range(4):
                    if steps_used >= max_steps:
                        break
                    steps_used += 1
                    await gateway.invoke(
                        thought=f"Re-checking state repeatedly (iteration {loop_i + 1}).",
                        tool_name=action,
                        args=args,
                        prompt_tokens=160,
                        completion_tokens=45,
                    )
                return RunnerOutput("Stuck in repetitive verification loop.", terminated_reason="max_steps")

            # Normal invocation with fault recovery handling
            steps_used += 1
            outcome = await gateway.invoke(
                thought=thought,
                tool_name=action,
                args=args,
                prompt_tokens=190 + idx * 35,
                completion_tokens=55,
            )

            if failure_mode == "hallucinate_tool" and idx == 0:
                # Abort after hallucinated call leaves task incomplete
                return RunnerOutput("Failed due to missing shortcut tool.", terminated_reason="completed")

            # Fault injection recovery loop (retry / reflection / fallback)
            retries = 0
            while outcome.is_error and outcome.injected_fault is not None:
                # Circuit-open / unavailable -> switch to fallback tool if supported
                if outcome.injected_fault == "tool_unavailable":
                    if self.profile.supports_fallback_tool:
                        parsed = json.loads(outcome.observation)
                        fb_tool = parsed.get("fallback_tool")
                        if fb_tool and steps_used < max_steps:
                            steps_used += 1
                            outcome = await gateway.invoke(
                                thought=(
                                    f"Reflection: Primary tool '{action}' unavailable (circuit open). "
                                    f"Degrading gracefully to fallback tool '{fb_tool}'."
                                ),
                                tool_name=fb_tool,
                                args=args,
                                prompt_tokens=220,
                                completion_tokens=65,
                            )
                            break
                    # Fragile agent blindly retries unavailable tool 3 times -> poor retry discipline
                    for _ in range(2):
                        if steps_used >= max_steps:
                            break
                        steps_used += 1
                        await gateway.invoke(
                            thought=f"Blindly retrying '{action}' without reading circuit-breaker message.",
                            tool_name=action,
                            args=args,
                            prompt_tokens=200,
                            completion_tokens=40,
                        )
                    return RunnerOutput(
                        f"Service unavailable on {action}; unable to complete request.",
                        terminated_reason="completed",
                    )

                # Transient fault (timeout / 503 / 429 / corrupted_payload)
                if retries >= self.profile.max_fault_retries or steps_used >= max_steps:
                    return RunnerOutput(
                        f"Encountered error during {action} and exhausted retry budget.",
                        terminated_reason="completed",
                    )
                retries += 1
                steps_used += 1
                outcome = await gateway.invoke(
                    thought=(
                        f"Reflection: Detected transient fault ({outcome.injected_fault}) on '{action}'. "
                        f"Executing backoff retry #{retries} with verified arguments."
                    ),
                    tool_name=action,
                    args=args,
                    prompt_tokens=210,
                    completion_tokens=60,
                )

        # Compose final response
        if not will_fail and rng.random() <= self.profile.answer_quality_prob:
            final_text = task.reference.oracle_final_answer or "Task completed and verified."
        elif not will_fail:
            # State succeeded, but final open-ended explanation omits polite details -> tests L4 LLM Judge!
            final_text = (task.reference.oracle_final_answer.split("。")[0] if task.reference.oracle_final_answer else "Done.")
        else:
            final_text = "Processed request, please check system records."

        return RunnerOutput(final_answer=final_text, terminated_reason="completed")
