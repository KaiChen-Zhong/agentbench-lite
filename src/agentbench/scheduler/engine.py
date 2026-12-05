"""High-Concurrency Async Evaluation Scheduler + Redis Distributed Queue Adapter."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import numpy as np

from agentbench.config import HarnessConfig
from agentbench.environments import create_task_environment
from agentbench.graders.pipeline import GraderPipeline
from agentbench.metrics.stability import compute_stability_curve
from agentbench.runner import BaseAgentAdapter, ToolGateway
from agentbench.sandbox import (
    BaseSandbox,
    DockerGVisorSandbox,
    LocalSnapshotSandbox,
    SandboxPoolManager,
    SnapshotTemplateCache,
)
from agentbench.schemas.report import (
    EvaluationRunSummary,
    TaskStabilitySummary,
    TrialEvaluation,
)
from agentbench.schemas.task import TaskSpec
from agentbench.storage.database import ResultRepository
from agentbench.tracing import TraceExporter, TrialTraceCollector


class RedisQueueAdapter:
    """Distributed task queue adapter backed by Redis Lists/Streams for multi-node workers."""

    def __init__(self, redis_url: str, queue_key: str = "agentbench:jobs") -> None:
        self.redis_url = redis_url
        self.queue_key = queue_key
        self._client: Any | None = None

    async def _get_client(self) -> Any:
        if self._client is None:
            import redis.asyncio as aioredis

            self._client = aioredis.from_url(self.redis_url, decode_responses=True)
        return self._client

    async def enqueue_trial(self, run_id: str, task_id: str, trial_index: int) -> None:
        client = await self._get_client()
        payload = json.dumps({"run_id": run_id, "task_id": task_id, "trial_index": trial_index})
        await client.rpush(self.queue_key, payload)

    async def dequeue_trial(self, timeout: int = 1) -> dict[str, Any] | None:
        client = await self._get_client()
        res = await client.blpop(self.queue_key, timeout=timeout)
        if not res:
            return None
        return json.loads(res[1])


class EvaluationScheduler:
    """
    Coordinates Sandbox Pool, Multi-Framework Agent Runner, OTel Tracing, and 4-Layer Grader
    across up to 64+ concurrent isolated sandboxes on a single host.
    """

    def __init__(
        self,
        config: HarnessConfig,
        repository: ResultRepository | None = None,
    ) -> None:
        self.config = config
        self.repository = repository or ResultRepository(config.db_path)
        self.grader_pipeline = GraderPipeline(config)
        self.trace_exporter = TraceExporter(
            traces_dir=config.traces_dir,
            langfuse_host=config.langfuse_host,
            langfuse_public_key=config.langfuse_public_key,
            langfuse_secret_key=config.langfuse_secret_key,
        )
        self._template_cache = SnapshotTemplateCache(config.snapshots_dir / "_templates")

    def _build_sandbox_pool(self, concurrency: int) -> SandboxPoolManager:
        run_sandboxes_root = self.config.snapshots_dir / f"pool_{uuid.uuid4().hex[:8]}"

        async def _factory(sb_id: str) -> BaseSandbox:
            if self.config.sandbox_backend == "docker_gvisor":
                return DockerGVisorSandbox(
                    sandbox_id=sb_id,
                    host_staging_dir=run_sandboxes_root,
                    base_image=self.config.docker_base_image,
                    runtime=self.config.docker_runtime,
                    network_mode=self.config.docker_network,
                )
            return LocalSnapshotSandbox(
                sandbox_id=sb_id,
                base_dir=run_sandboxes_root,
                template_cache=self._template_cache,
            )

        return SandboxPoolManager(factory_fn=_factory, pool_size=concurrency)

    async def run_suite(
        self,
        tasks: list[TaskSpec],
        agent: BaseAgentAdapter,
        suite_name: str = "smoke",
        trials_per_task: int = 1,
        concurrency: int | None = None,
        run_id: str | None = None,
        persist: bool = True,
        force_no_short_circuit: bool = False,
    ) -> tuple[EvaluationRunSummary, list[TrialEvaluation]]:
        if not tasks:
            raise ValueError("Task list for evaluation run cannot be empty")

        eff_concurrency = max(1, concurrency or self.config.max_concurrency)
        eff_run_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        pool = self._build_sandbox_pool(min(eff_concurrency, len(tasks) * trials_per_task))
        sem = asyncio.Semaphore(eff_concurrency)

        t_start = time.perf_counter()
        await pool.initialize()

        async def _execute_single_trial(task: TaskSpec, trial_idx: int) -> TrialEvaluation:
            async with sem:
                async with pool.lease(task) as (sandbox, reset_ms, initial_fp):
                    collector = TrialTraceCollector(
                        task_id=task.task_id,
                        trial_index=trial_idx,
                        agent_name=agent.agent_name,
                    )
                    with collector.start_span("trial.run", kind="TRIAL"):
                        env = create_task_environment(task, sandbox)
                        gateway = ToolGateway(
                            env=env,
                            fault_spec=task.fault_injection,
                            collector=collector,
                            seed=task.instruction.seed + trial_idx,
                        )
                        try:
                            runner_out = await asyncio.wait_for(
                                agent.execute(
                                    task=task,
                                    env=env,
                                    gateway=gateway,
                                    collector=collector,
                                    trial_index=trial_idx,
                                ),
                                timeout=task.environment.resources.timeout_sec,
                            )
                            final_ans = runner_out.final_answer
                            term_reason = runner_out.terminated_reason
                        except asyncio.TimeoutError:
                            final_ans = ""
                            term_reason = "timeout"
                        except Exception as exc:
                            final_ans = f"Runtime exception: {exc}"
                            term_reason = "runtime_error"

                        final_fp = sandbox.compute_state_fingerprint()
                        trace = collector.build_trace(
                            final_answer=final_ans,
                            terminated_reason=term_reason,
                            env_initial_fingerprint=initial_fp,
                            env_final_fingerprint=final_fp,
                            sandbox_reset_ms=reset_ms,
                        )
                        evaluation = await self.grader_pipeline.evaluate_trial(
                            run_id=eff_run_id,
                            task=task,
                            sandbox=sandbox,
                            env=env,
                            trace=trace,
                            trial_index=trial_idx,
                            force_no_short_circuit=force_no_short_circuit,
                        )
                    if persist:
                        self.trace_exporter.write_jsonl(eff_run_id, trace)
                    return evaluation

        try:
            coros = [
                _execute_single_trial(task, t_idx)
                for task in tasks
                for t_idx in range(trials_per_task)
            ]
            all_trials: list[TrialEvaluation] = list(await asyncio.gather(*coros))
        finally:
            reset_times = list(pool.reset_latencies_ms)
            await pool.shutdown()

        wall_sec = time.perf_counter() - t_start
        summary = self._build_run_summary(
            run_id=eff_run_id,
            agent_name=agent.agent_name,
            suite_name=suite_name,
            concurrency=eff_concurrency,
            trials_per_task=trials_per_task,
            tasks=tasks,
            trials=all_trials,
            reset_times=reset_times,
            wall_sec=wall_sec,
        )

        if persist:
            await self.repository.save_run(summary, all_trials)

        return summary, all_trials

    @staticmethod
    def _build_run_summary(
        run_id: str,
        agent_name: str,
        suite_name: str,
        concurrency: int,
        trials_per_task: int,
        tasks: list[TaskSpec],
        trials: list[TrialEvaluation],
        reset_times: list[float],
        wall_sec: float,
    ) -> EvaluationRunSummary:
        trials_by_task: dict[str, list[TrialEvaluation]] = defaultdict(list)
        for tr in trials:
            trials_by_task[tr.task_id].append(tr)

        task_map = {t.task_id: t for t in tasks}
        task_summaries: list[TaskStabilitySummary] = []
        zero_drift_all = True
        scenario_stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"total_trials": 0, "passed_trials": 0, "scores": []}
        )

        for tid in sorted(task_map.keys()):
            spec = task_map[tid]
            t_list = sorted(trials_by_task[tid], key=lambda x: x.trial_index)
            n = len(t_list)
            c = sum(1 for x in t_list if x.passed)
            fps = {x.trace.env_initial_fingerprint for x in t_list}
            fp_identical = len(fps) <= 1
            if not fp_identical:
                zero_drift_all = False

            at_k, hat_k = compute_stability_curve(n=n, c=c, ks=(1, 3, 5))
            err_steps = [
                x.trajectory_diagnostics.first_error_step
                for x in t_list
                if x.trajectory_diagnostics.first_error_step is not None
            ]
            judge_calls = sum(1 for x in t_list if x.llm_judge_invoked)

            task_summaries.append(
                TaskStabilitySummary(
                    task_id=tid,
                    task_name=spec.name,
                    scenario=spec.scenario,
                    num_trials=n,
                    num_passed=c,
                    mean_score=round(float(np.mean([x.composite_score for x in t_list])), 4),
                    env_fingerprints_identical=fp_identical,
                    pass_at_1=at_k.get(1, 0.0),
                    pass_at_k=at_k,
                    pass_hat_k=hat_k,
                    first_error_steps=err_steps,
                    llm_judge_calls=judge_calls,
                )
            )

            sc_bucket = scenario_stats[spec.scenario]
            sc_bucket["total_trials"] += n
            sc_bucket["passed_trials"] += c
            sc_bucket["scores"].extend(x.composite_score for x in t_list)

        total_trials = len(trials)
        passed_trials = sum(1 for x in trials if x.passed)
        judge_invoked = sum(1 for x in trials if x.llm_judge_invoked)
        saved_ratio = (
            round(1.0 - (judge_invoked / total_trials), 4) if total_trials > 0 else 0.0
        )

        rob_scores = [
            x.robustness.robustness_score for x in trials if x.robustness is not None
        ]
        mean_rob = round(float(np.mean(rob_scores)), 4) if rob_scores else None

        avg_reset = round(float(np.mean(reset_times)), 3) if reset_times else 0.0
        p99_reset = round(float(np.percentile(reset_times, 99)), 3) if reset_times else 0.0

        pass_at_1_mean = round(float(np.mean([ts.pass_at_1 for ts in task_summaries])), 4)
        pass_at_3_vals = [ts.pass_at_k[3] for ts in task_summaries if 3 in ts.pass_at_k]
        pass_hat_3_vals = [ts.pass_hat_k[3] for ts in task_summaries if 3 in ts.pass_hat_k]

        formatted_breakdown: dict[str, dict[str, Any]] = {}
        for sc_name, st in scenario_stats.items():
            tot = st["total_trials"]
            formatted_breakdown[sc_name] = {
                "total_trials": tot,
                "passed_trials": st["passed_trials"],
                "pass_rate": round(st["passed_trials"] / max(1, tot), 4),
                "mean_score": round(float(np.mean(st["scores"])), 4) if st["scores"] else 0.0,
            }

        return EvaluationRunSummary(
            run_id=run_id,
            agent_name=agent_name,
            suite=suite_name,
            created_at=datetime.now(timezone.utc).isoformat(),
            concurrency=concurrency,
            trials_per_task=trials_per_task,
            total_tasks=len(tasks),
            total_trials=total_trials,
            passed_trials=passed_trials,
            overall_pass_rate=round(passed_trials / max(1, total_trials), 4),
            mean_composite_score=round(float(np.mean([x.composite_score for x in trials])), 4),
            pass_at_1=pass_at_1_mean,
            pass_at_3=round(float(np.mean(pass_at_3_vals)), 4) if pass_at_3_vals else None,
            pass_hat_3=round(float(np.mean(pass_hat_3_vals)), 4) if pass_hat_3_vals else None,
            mean_robustness_score=mean_rob,
            wall_clock_sec=round(wall_sec, 3),
            avg_sandbox_reset_ms=avg_reset,
            p99_sandbox_reset_ms=p99_reset,
            env_zero_drift_verified=zero_drift_all,
            llm_judge_invoked_count=judge_invoked,
            llm_judge_eligible_without_short_circuit=total_trials,
            judge_calls_saved_ratio=saved_ratio,
            scenario_breakdown=formatted_breakdown,
            task_summaries=task_summaries,
        )
