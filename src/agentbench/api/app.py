"""FastAPI Backend Server exposing Evaluation Runs, Trace Diagnostics, Task Browser & CI Gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from agentbench.config import HarnessConfig
from agentbench.metrics.bootstrap_gate import evaluate_paired_bootstrap_gate
from agentbench.runner import AGENT_PROFILES, create_agent_adapter
from agentbench.scheduler import EvaluationScheduler
from agentbench.schemas.task import load_tasks_from_dir
from agentbench.storage import ResultRepository


STATIC_DIR = Path(__file__).parent / "static"


class TriggerRunRequest(BaseModel):
    suite: str = Field(default="smoke")
    agent: str = Field(default="baseline_v1")
    trials_per_task: int = Field(default=1, ge=1, le=10)
    concurrency: int = Field(default=32, ge=1, le=128)


class GateCompareRequest(BaseModel):
    baseline_run_id: str
    candidate_run_id: str
    max_allowed_drop: float = Field(default=0.04, ge=0.0, le=0.5)
    confidence_level: float = Field(default=0.95, ge=0.80, le=0.999)


def create_app(config: HarnessConfig | None = None) -> FastAPI:
    cfg = config or HarnessConfig()
    repo = ResultRepository(cfg.db_path)
    scheduler = EvaluationScheduler(cfg, repository=repo)

    app = FastAPI(
        title="AgentBench-Lite Platform API",
        version="0.1.0",
        description="Multi-Scenario AI Agent Automated Evaluation Harness & Statistical CI Quality Gate",
    )

    @app.get("/", response_class=HTMLResponse)
    async def serve_dashboard() -> str:
        index_file = STATIC_DIR / "index.html"
        return index_file.read_text(encoding="utf-8")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "sandbox_backend": cfg.sandbox_backend,
            "max_concurrency": cfg.max_concurrency,
            "available_sim_agents": list(AGENT_PROFILES.keys()),
        }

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
                    "tools": t.instruction.available_tools,
                }
                for t in tasks[:limit]
            ],
        }

    @app.get("/api/runs")
    async def list_runs(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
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
    async def trigger_run(req: TriggerRunRequest) -> dict[str, Any]:
        tasks = load_tasks_from_dir(cfg.tasks_dir, suite=req.suite)
        if not tasks:
            raise HTTPException(
                status_code=400,
                detail=f"No tasks found for suite='{req.suite}' in {cfg.tasks_dir}. Run `agentbench generate-tasks` first.",
            )
        adapter = create_agent_adapter(req.agent, cfg)
        summary, _ = await scheduler.run_suite(
            tasks=tasks,
            agent=adapter,
            suite_name=req.suite,
            trials_per_task=req.trials_per_task,
            concurrency=req.concurrency,
            persist=True,
        )
        return summary.model_dump(mode="json")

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
