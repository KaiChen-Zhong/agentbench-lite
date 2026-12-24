"""High-Concurrency Async Evaluation Scheduler with Checkpoint/Resume, Artifact Offload & Live Progress."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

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
from agentbench.scheduler.distributed import (
    BaseWorkQueue,
    RedisStreamWorkQueue,
    TrialWorkItem,
)
from agentbench.schemas.report import (
    EvaluationRunSummary,
    RunJobStatus,
    TaskStabilitySummary,
    TrialEvaluation,
)
from agentbench.schemas.task import TaskSpec
from agentbench.storage import ResultRepository, create_artifact_store
from agentbench.tracing import TraceExporter, TrialTraceCollector


ProgressCallback = Callable[[RunJobStatus], Awaitable[None]]


class EvaluationScheduler:
    """
    Production Evaluation Harness Scheduler supporting:
    1. 64+ concurrent pooled sandboxes on a single host
    2. Crash-safe incremental per-trial Checkpoint & Resume (`resume=True`)
    3. Gzipped LocalFS / S3-MinIO Trace Artifact Offloading
    4. Live progress event callbacks (driving FastAPI SSE progress bar)
    5. Redis Streams horizontal fan-out via `dispatch_distributed_run()`
    """

    def __init__(
        self,
        config: HarnessConfig,
        repository: ResultRepository | None = None,
    ) -> None:
        self.config = config
        self.repository = repository or ResultRepository(config.db_path)
        self.artifact_store = create_artifact_store(
            config.workspace_dir,
            s3_endpoint=config.s3_endpoint,
            s3_bucket=config.s3_bucket,
        )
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

    async def execute_single_isolated_trial(
        self,
        run_id: str,
        task: TaskSpec,
        agent: BaseAgentAdapter,
        trial_index: int = 0,
        force_no_short_circuit: bool = False,
        persist_artifacts: bool = True,
    ) -> TrialEvaluation:
        """Execute a single trial in a dedicated ephemeral sandbox (used by DistributedEvalWorker)."""
        pool = self._build_sandbox_pool(1)
        await pool.initialize()
        try:
            async with pool.lease(task) as (sandbox, reset_ms, initial_fp):
                return await self._run_trial_in_sandbox(
                    run_id=run_id,
                    task=task,
                    agent=agent,
                    sandbox=sandbox,
                    reset_ms=reset_ms,
                    initial_fp=initial_fp,
                    trial_index=trial_index,
                    force_no_short_circuit=force_no_short_circuit,
                    persist_artifacts=persist_artifacts,
                )
        finally:
            await pool.shutdown()

    async def _run_trial_in_sandbox(
        self,
        run_id: str,
        task: TaskSpec,
        agent: BaseAgentAdapter,
        sandbox: BaseSandbox,
        reset_ms: float,
        initial_fp: str,
        trial_index: int,
        force_no_short_circuit: bool,
        persist_artifacts: bool,
    ) -> TrialEvaluation:
        collector = TrialTraceCollector(
            task_id=task.task_id,
            trial_index=trial_index,
            agent_name=agent.agent_name,
        )
        with collector.start_span("trial.run", kind="TRIAL"):
            env = create_task_environment(task, sandbox)
            gateway = ToolGateway(
                env=env,
                fault_spec=task.fault_injection,
                collector=collector,
                seed=task.instruction.seed + trial_index,
            )
            try:
                eff_timeout = task.environment.resources.timeout_sec
                if agent.agent_name.startswith("openai:"):
                    eff_timeout = max(eff_timeout, 150.0)
                runner_out = await asyncio.wait_for(
                    agent.execute(
                        task=task,
                        env=env,
                        gateway=gateway,
                        collector=collector,
                        trial_index=trial_index,
                    ),
                    timeout=eff_timeout,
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
                run_id=run_id,
                task=task,
                sandbox=sandbox,
                env=env,
                trace=trace,
                trial_index=trial_index,
                force_no_short_circuit=force_no_short_circuit,
            )
            # Clean up real browser instance if Playwright engine was used
            close_fn = getattr(env, "close", None)
            if callable(close_fn):
                await close_fn()

        if persist_artifacts:
            self.trace_exporter.write_jsonl(run_id, trace)
            uri = await self.artifact_store.put_json(
                key=f"{run_id}/{task.task_id}_t{trial_index}",
                payload=trace.model_dump(mode="json"),
            )
            evaluation.trace_artifact_uri = uri
        return evaluation

    async def dispatch_distributed_run(
        self,
        tasks: list[TaskSpec],
        agent_spec: str,
        suite_name: str,
        trials_per_task: int = 1,
        run_id: str | None = None,
        job_id: str | None = None,
        queue: BaseWorkQueue | None = None,
    ) -> tuple[str, str, int]:
        """Fan out trial work items into Redis Streams for consumption by horizontal `agentbench worker` nodes."""
        eff_run_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        eff_job_id = job_id or f"job_{uuid.uuid4().hex[:10]}"
        q = queue or RedisStreamWorkQueue(
            redis_url=self.config.redis_url,
            stream_key=self.config.redis_stream_key,
            consumer_group=self.config.redis_consumer_group,
        )
        completed_keys = await self.repository.get_completed_trial_keys(eff_run_id)
        items = [
            TrialWorkItem(
                run_id=eff_run_id,
                job_id=eff_job_id,
                task_id=task.task_id,
                trial_index=t_idx,
                agent_spec=agent_spec,
                suite=suite_name,
            )
            for task in tasks
            for t_idx in range(trials_per_task)
            if (task.task_id, t_idx) not in completed_keys
        ]
        now_iso = datetime.now(timezone.utc).isoformat()
        await self.repository.upsert_job(
            RunJobStatus(
                job_id=eff_job_id,
                run_id=eff_run_id,
                suite=suite_name,
                agent_name=agent_spec,
                status="QUEUED",
                total_trials=len(tasks) * trials_per_task,
                completed_trials=len(completed_keys),
                resumed_from_checkpoint=len(completed_keys),
                created_at=now_iso,
                updated_at=now_iso,
            )
        )
        await q.enqueue_batch(items)
        return eff_job_id, eff_run_id, len(items)

    async def run_suite(
        self,
        tasks: list[TaskSpec],
        agent: BaseAgentAdapter,
        suite_name: str = "smoke",
        trials_per_task: int = 1,
        concurrency: int | None = None,
        run_id: str | None = None,
        job_id: str | None = None,
        persist: bool = True,
        resume: bool = False,
        force_no_short_circuit: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> tuple[EvaluationRunSummary, list[TrialEvaluation]]:
        if not tasks:
            raise ValueError("Task list for evaluation run cannot be empty")

        eff_concurrency = max(1, concurrency or self.config.max_concurrency)
        eff_run_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        eff_job_id = job_id or f"job_{uuid.uuid4().hex[:10]}"
        total_planned = len(tasks) * trials_per_task

        # Checkpoint / Resume: reload already-completed trials for this `run_id`
        existing_trials: list[TrialEvaluation] = []
        completed_keys: set[tuple[str, int]] = set()
        if resume and persist:
            existing_trials = await self.repository.get_trials(eff_run_id)
            completed_keys = {(tr.task_id, tr.trial_index) for tr in existing_trials}

        pending_pairs = [
            (task, t_idx)
            for task in tasks
            for t_idx in range(trials_per_task)
            if (task.task_id, t_idx) not in completed_keys
        ]

        now_iso = datetime.now(timezone.utc).isoformat()
        job_state = RunJobStatus(
            job_id=eff_job_id,
            run_id=eff_run_id,
            suite=suite_name,
            agent_name=agent.agent_name,
            status="RUNNING",
            total_trials=total_planned,
            completed_trials=len(existing_trials),
            passed_trials=sum(1 for t in existing_trials if t.passed),
            failed_trials=sum(1 for t in existing_trials if not t.passed),
            resumed_from_checkpoint=len(existing_trials),
            created_at=now_iso,
            updated_at=now_iso,
        )
        if persist:
            await self.repository.upsert_job(job_state)
        if on_progress:
            await on_progress(job_state.model_copy())

        t_start = time.perf_counter()
        reset_times: list[float] = []
        new_trials: list[TrialEvaluation] = []
        progress_lock = asyncio.Lock()

        if pending_pairs:
            pool = self._build_sandbox_pool(min(eff_concurrency, len(pending_pairs)))
            sem = asyncio.Semaphore(eff_concurrency)
            await pool.initialize()

            async def _execute_pair(task: TaskSpec, trial_idx: int) -> TrialEvaluation:
                async with sem:
                    async with pool.lease(task) as (sandbox, reset_ms, initial_fp):
                        ev = await self._run_trial_in_sandbox(
                            run_id=eff_run_id,
                            task=task,
                            agent=agent,
                            sandbox=sandbox,
                            reset_ms=reset_ms,
                            initial_fp=initial_fp,
                            trial_index=trial_idx,
                            force_no_short_circuit=force_no_short_circuit,
                            persist_artifacts=persist,
                        )
                    if persist:
                        await self.repository.save_single_trial(ev)
                    async with progress_lock:
                        job_state.completed_trials += 1
                        if ev.passed:
                            job_state.passed_trials += 1
                        else:
                            job_state.failed_trials += 1
                        job_state.current_task_id = task.task_id
                        job_state.updated_at = datetime.now(timezone.utc).isoformat()
                        if on_progress:
                            await on_progress(job_state.model_copy())
                        # Persist job progress periodically (every 5 trials or at end) to minimize SQLite writes
                        if persist and (job_state.completed_trials % 5 == 0 or job_state.completed_trials == total_planned):
                            await self.repository.upsert_job(job_state)
                    return ev

            try:
                new_trials = list(
                    await asyncio.gather(*[_execute_pair(t, idx) for t, idx in pending_pairs])
                )
            except Exception as exc:
                job_state.status = "FAILED"
                job_state.error_message = str(exc)
                job_state.updated_at = datetime.now(timezone.utc).isoformat()
                if persist:
                    await self.repository.upsert_job(job_state)
                if on_progress:
                    await on_progress(job_state.model_copy())
                raise
            finally:
                reset_times = list(pool.reset_latencies_ms)
                await pool.shutdown()

        all_trials = existing_trials + new_trials
        wall_sec = time.perf_counter() - t_start
        summary = self._build_run_summary(
            run_id=eff_run_id,
            agent_name=agent.agent_name,
            suite_name=suite_name,
            concurrency=eff_concurrency,
            trials_per_task=trials_per_task,
            tasks=tasks,
            trials=all_trials,
            reset_times=reset_times or [t.trace.sandbox_reset_ms for t in all_trials],
            wall_sec=wall_sec,
        )

        job_state.status = "COMPLETED"
        job_state.completed_trials = len(all_trials)
        job_state.passed_trials = summary.passed_trials
        job_state.failed_trials = summary.total_trials - summary.passed_trials
        job_state.updated_at = datetime.now(timezone.utc).isoformat()
        if persist:
            await self.repository.save_run(summary, all_trials)
            await self.repository.upsert_job(job_state)
        if on_progress:
            await on_progress(job_state.model_copy())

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
            fps = {x.trace.env_initial_fingerprint for x in t_list if x.trace.env_initial_fingerprint}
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
                    mean_score=round(float(np.mean([x.composite_score for x in t_list])), 4) if t_list else 0.0,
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
            mean_composite_score=round(float(np.mean([x.composite_score for x in trials])), 4) if trials else 0.0,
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
