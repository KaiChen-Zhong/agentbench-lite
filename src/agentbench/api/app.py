"""Production FastAPI Server: 202 Async Jobs + SSE Live Progress, Auth/RateLimit, Prometheus & Flywheel."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from agentbench.config import HarnessConfig
from agentbench.flywheel import TraceToTaskFlywheel
from agentbench.graders.judge_calibration import run_judge_calibration
from agentbench.metrics.bootstrap_gate import evaluate_paired_bootstrap_gate
from agentbench.runner import AGENT_PROFILES, create_agent_adapter
from agentbench.sandbox import run_sandbox_security_probes
from agentbench.scheduler import EvaluationScheduler
from agentbench.schemas.report import RunJobStatus
from agentbench.schemas.task import load_tasks_from_dir
from agentbench.storage import ResultRepository


STATIC_DIR = Path(__file__).parent / "static"


class TriggerRunRequest(BaseModel):
    suite: str = Field(default="smoke")
    agent: str = Field(default="baseline_v1")
    trials_per_task: int = Field(default=1, ge=1, le=10)
    concurrency: int = Field(default=32, ge=1, le=128)
    run_id: str | None = None
    resume: bool = False


class GateCompareRequest(BaseModel):
    baseline_run_id: str
    candidate_run_id: str
    max_allowed_drop: float = Field(default=0.04, ge=0.0, le=0.5)
    confidence_level: float = Field(default=0.95, ge=0.80, le=0.999)


def create_app(config: HarnessConfig | None = None) -> FastAPI:
    cfg = config or HarnessConfig()
    repo = ResultRepository(cfg.db_path)
    scheduler = EvaluationScheduler(cfg, repository=repo)

    # In-process pub/sub queues for SSE live job streaming + sliding-window IP rate limiter
    job_subscribers: dict[str, list[asyncio.Queue[RunJobStatus]]] = defaultdict(list)
    rate_buckets: dict[str, deque[float]] = defaultdict(deque)
    bg_tasks: set[asyncio.Task[Any]] = set()

    app = FastAPI(
        title="AgentBench-Lite Production Evaluation Platform",
        version="0.2.0",
        description="Multi-Scenario AI Agent Harness, 4-Layer Grader, Bad-Case Flywheel & Bootstrap CI Gate",
    )

    @app.middleware("http")
    async def auth_and_rate_limit_middleware(request: Request, call_next):
        path = request.url.path
        # Protect mutating API routes with optional Bearer token when AGENTBENCH_API_TOKEN is set
        if cfg.api_token and path.startswith("/api/") and request.method in ("POST", "PUT", "DELETE"):
            auth_hdr = request.headers.get("Authorization", "")
            if auth_hdr != f"Bearer {cfg.api_token}":
                return PlainTextResponse("Unauthorized: invalid Bearer token", status_code=401)

        # Sliding-window per-client rate limiter on API endpoints
        if path.startswith("/api/") and cfg.rate_limit_rpm > 0:
            client_ip = request.client.host if request.client else "local"
            now = time.monotonic()
            bucket = rate_buckets[client_ip]
            while bucket and now - bucket[0] > 60.0:
                bucket.popleft()
            if len(bucket) >= cfg.rate_limit_rpm:
                return PlainTextResponse("Too Many Requests (rate limit exceeded)", status_code=429)
            bucket.append(now)

        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    async def serve_dashboard() -> str:
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.2.0",
            "sandbox_backend": cfg.sandbox_backend,
            "queue_backend": cfg.queue_backend,
            "web_engine": cfg.web_engine,
            "max_concurrency": cfg.max_concurrency,
            "auth_enabled": bool(cfg.api_token),
            "available_sim_agents": list(AGENT_PROFILES.keys()),
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics() -> str:
        """Prometheus exposition format metrics for Grafana / alerting integration."""
        runs = await repo.list_runs(limit=500)
        gates = await repo.list_gate_verdicts(limit=500)
        total_runs = len(runs)
        total_trials = sum(r.total_trials for r in runs)
        passed_trials = sum(r.passed_trials for r in runs)
        judge_invoked = sum(r.llm_judge_invoked_count for r in runs)
        judge_saved = max(0, total_trials - judge_invoked)
        avg_reset = (sum(r.avg_sandbox_reset_ms for r in runs) / total_runs) if total_runs else 0.0
        gate_blocks = sum(1 for g in gates if g.verdict == "BLOCK")

        lines = [
            "# HELP agentbench_runs_total Total evaluation runs completed",
            "# TYPE agentbench_runs_total counter",
            f"agentbench_runs_total {total_runs}",
            "# HELP agentbench_trials_total Total sandbox trials executed",
            "# TYPE agentbench_trials_total counter",
            f"agentbench_trials_total {total_trials}",
            "# HELP agentbench_trials_passed_total Total trials passing all active grader layers",
            "# TYPE agentbench_trials_passed_total counter",
            f"agentbench_trials_passed_total {passed_trials}",
            "# HELP agentbench_judge_calls_saved_total LLM Judge invocations avoided via 4-layer short-circuit",
            "# TYPE agentbench_judge_calls_saved_total counter",
            f"agentbench_judge_calls_saved_total {judge_saved}",
            "# HELP agentbench_gate_blocks_total Total PRs blocked by Paired Bootstrap CI Gate",
            "# TYPE agentbench_gate_blocks_total counter",
            f"agentbench_gate_blocks_total {gate_blocks}",
            "# HELP agentbench_sandbox_reset_ms_avg Average sandbox snapshot reset latency in ms",
            "# TYPE agentbench_sandbox_reset_ms_avg gauge",
            f"agentbench_sandbox_reset_ms_avg {avg_reset:.3f}",
        ]
        return "\n".join(lines) + "\n"

    @app.get("/api/tasks")
    async def list_tasks(
        suite: str | None = Query(default=None),
        scenario: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> dict[str, Any]:
        tasks = load_tasks_from_dir(cfg.tasks_dir, suite=suite, scenario=scenario)
        return {
            "total": len(tasks),
            "items": [
                {
                    "task_id": t.task_id,
                    "name": t.name,
                    "suite": t.suite,
                    "scenario": t.scenario,
                    "difficulty": t.difficulty,
                    "fault_injection": t.fault_injection.enabled,
                    "llm_rubric": t.reference.llm_rubric.enabled,
                    "tags": t.tags,
                    "tools": t.instruction.available_tools,
                }
                for t in tasks[:limit]
            ],
        }

    @app.get("/api/runs")
    async def list_runs(limit: int = Query(default=40, ge=1, le=200)) -> dict[str, Any]:
        runs = await repo.list_runs(limit=limit)
        return {"items": [r.model_dump(mode="json") for r in runs]}

    @app.get("/api/runs/{run_id}")
    async def get_run_detail(run_id: str) -> dict[str, Any]:
        summary = await repo.get_run(run_id)
        if summary is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return summary.model_dump(mode="json")

    @app.get("/api/runs/{run_id}/trials")
    async def get_run_trials(
        run_id: str,
        task_id: str | None = Query(default=None),
        failed_only: bool = Query(default=False),
    ) -> dict[str, Any]:
        trials = await repo.get_trials(run_id=run_id, task_id=task_id, failed_only=failed_only)
        return {
            "total": len(trials),
            "items": [t.model_dump(mode="json") for t in trials],
        }

    @app.post("/api/runs")
    async def trigger_run_sync(req: TriggerRunRequest) -> dict[str, Any]:
        """Synchronous evaluation trigger (convenient for short smoke suites & tests)."""
        tasks = load_tasks_from_dir(cfg.tasks_dir, suite=req.suite)
        if not tasks:
            raise HTTPException(
                status_code=400,
                detail=f"No tasks found for suite='{req.suite}' in {cfg.tasks_dir}.",
            )
        adapter = create_agent_adapter(req.agent, cfg)
        summary, _ = await scheduler.run_suite(
            tasks=tasks,
            agent=adapter,
            suite_name=req.suite,
            trials_per_task=req.trials_per_task,
            concurrency=req.concurrency,
            run_id=req.run_id,
            resume=req.resume,
            persist=True,
        )
        return summary.model_dump(mode="json")

    @app.post("/api/runs/async", status_code=202)
    async def trigger_run_async(req: TriggerRunRequest) -> dict[str, Any]:
        """Production non-blocking 202 Accepted trigger avoiding gateway timeouts on long LLM runs."""
        tasks = load_tasks_from_dir(cfg.tasks_dir, suite=req.suite)
        if not tasks:
            raise HTTPException(
                status_code=400,
                detail=f"No tasks found for suite='{req.suite}' in {cfg.tasks_dir}.",
            )
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        run_id = req.run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        initial_job = RunJobStatus(
            job_id=job_id,
            run_id=run_id,
            suite=req.suite,
            agent_name=req.agent,
            status="QUEUED",
            total_trials=len(tasks) * req.trials_per_task,
            created_at=now_iso,
            updated_at=now_iso,
        )
        await repo.upsert_job(initial_job)

        async def _broadcast(state: RunJobStatus) -> None:
            for q in list(job_subscribers.get(job_id, [])):
                try:
                    q.put_nowait(state)
                except asyncio.QueueFull:
                    pass

        async def _bg_worker() -> None:
            try:
                adapter = create_agent_adapter(req.agent, cfg)
                await scheduler.run_suite(
                    tasks=tasks,
                    agent=adapter,
                    suite_name=req.suite,
                    trials_per_task=req.trials_per_task,
                    concurrency=req.concurrency,
                    run_id=run_id,
                    job_id=job_id,
                    resume=req.resume,
                    persist=True,
                    on_progress=_broadcast,
                )
            except Exception as exc:
                failed_state = initial_job.model_copy(
                    update={
                        "status": "FAILED",
                        "error_message": str(exc),
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                )
                await repo.upsert_job(failed_state)
                await _broadcast(failed_state)

        t = asyncio.create_task(_bg_worker())
        bg_tasks.add(t)
        t.add_done_callback(bg_tasks.discard)
        return initial_job.model_dump(mode="json")

    @app.get("/api/jobs")
    async def list_jobs() -> dict[str, Any]:
        jobs = await repo.list_jobs(limit=30)
        return {"items": [j.model_dump(mode="json") for j in jobs]}

    @app.get("/api/jobs/{job_id}")
    async def get_job_status(job_id: str) -> dict[str, Any]:
        job = await repo.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return job.model_dump(mode="json")

    @app.get("/api/jobs/{job_id}/events")
    async def stream_job_progress(job_id: str) -> StreamingResponse:
        """Server-Sent Events (SSE) endpoint pushing live trial completion progress to Web UI."""
        job = await repo.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")

        q: asyncio.Queue[RunJobStatus] = asyncio.Queue(maxsize=256)
        job_subscribers[job_id].append(q)

        async def event_stream() -> AsyncIterator[str]:
            try:
                # Immediately emit current persisted snapshot
                current = await repo.get_job(job_id)
                if current:
                    yield f"data: {json.dumps(current.model_dump(mode='json'), ensure_ascii=False)}\n\n"
                    if current.status in ("COMPLETED", "FAILED", "CANCELLED"):
                        return
                while True:
                    try:
                        state = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"data: {json.dumps(state.model_dump(mode='json'), ensure_ascii=False)}\n\n"
                        if state.status in ("COMPLETED", "FAILED", "CANCELLED"):
                            return
                    except asyncio.TimeoutError:
                        latest = await repo.get_job(job_id)
                        if latest:
                            yield f"data: {json.dumps(latest.model_dump(mode='json'), ensure_ascii=False)}\n\n"
                            if latest.status in ("COMPLETED", "FAILED", "CANCELLED"):
                                return
                        else:
                            return
            finally:
                if q in job_subscribers.get(job_id, []):
                    job_subscribers[job_id].remove(q)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/api/runs/{run_id}/flywheel")
    async def harvest_bad_cases_flywheel(run_id: str) -> dict[str, Any]:
        """Harvest failed trials from `run_id`, redact PII/secrets, and synthesize regression YAML tasks."""
        failed_trials = await repo.get_trials(run_id=run_id, failed_only=True)
        all_tasks = load_tasks_from_dir(cfg.tasks_dir)
        task_map = {t.task_id: t for t in all_tasks}
        flywheel = TraceToTaskFlywheel(cfg.tasks_dir / "flywheel_regressions")
        res = flywheel.harvest_failed_trials(failed_trials, task_map)
        return {
            "run_id": run_id,
            "failed_trials_scanned": res.failed_trials_scanned,
            "unique_failure_clusters": res.unique_failure_clusters,
            "tasks_generated": res.tasks_generated,
            "skipped_duplicates": res.skipped_duplicates,
            "cluster_counts": res.cluster_counts,
            "generated_files": res.generated_files,
        }

    @app.get("/api/judge/calibration")
    async def judge_calibration() -> dict[str, Any]:
        """Evaluate L4 LLM Judge alignment (Cohen's kappa & Spearman rho) against Human Golden Set."""
        report = await run_judge_calibration(cfg)
        return report.model_dump(mode="json")

    @app.get("/api/security/probes")
    async def sandbox_security_audit() -> dict[str, Any]:
        """Run 5-vector sandbox isolation & anti-escape probe suite."""
        checks = await run_sandbox_security_probes(cfg.workspace_dir / "_sec_probe")
        return {
            "all_passed": all(c.passed for c in checks),
            "checks": [{"vector": c.vector, "passed": c.passed, "detail": c.detail} for c in checks],
        }

    @app.post("/api/gate")
    async def compare_gate(req: GateCompareRequest) -> dict[str, Any]:
        base_run = await repo.get_run(req.baseline_run_id)
        cand_run = await repo.get_run(req.candidate_run_id)
        if not base_run or not cand_run:
            raise HTTPException(status_code=404, detail="Baseline or Candidate run_id not found")

        base_scores = {ts.task_id: ts.pass_at_1 for ts in base_run.task_summaries}
        cand_scores = {ts.task_id: ts.pass_at_1 for ts in cand_run.task_summaries}
        cand_trials = await repo.get_trials(req.candidate_run_id)

        try:
            verdict = evaluate_paired_bootstrap_gate(
                baseline_run_id=req.baseline_run_id,
                candidate_run_id=req.candidate_run_id,
                baseline_scores=base_scores,
                candidate_scores=cand_scores,
                candidate_trials=cand_trials,
                max_allowed_drop=req.max_allowed_drop,
                confidence_level=req.confidence_level,
                num_resamples=cfg.gate_bootstrap_resamples,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        await repo.save_gate_verdict(verdict)
        return verdict.model_dump(mode="json")

    @app.get("/api/gates")
    async def list_gates() -> dict[str, Any]:
        gates = await repo.list_gate_verdicts(limit=20)
        return {"items": [g.model_dump(mode="json") for g in gates]}

    return app
