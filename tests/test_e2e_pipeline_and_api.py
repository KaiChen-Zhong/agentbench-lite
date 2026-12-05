"""End-to-end integration tests for EvaluationScheduler, LangGraphReActAdapter, SQLite & FastAPI."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from agentbench.api import create_app
from agentbench.config import HarnessConfig
from agentbench.runner import LangGraphReActAdapter, ReActGraphState
from agentbench.scheduler import EvaluationScheduler
from agentbench.taskgen import generate_all_suites


@pytest.mark.asyncio
async def test_langgraph_react_adapter_and_full_api_workflow(tmp_path: Path) -> None:
    cfg = HarnessConfig(
        workspace_dir=tmp_path / "data",
        tasks_dir=tmp_path / "tasks",
        max_concurrency=16,
    )
    generate_all_suites(cfg.tasks_dir, smoke_count=9, full_count=12, robustness_count=6)

    # 1. Test LangGraphReActAdapter custom policy executing oracle plan steps
    async def simple_react_policy(state: ReActGraphState, task, _env):
        plan = task.reference.oracle_plan
        if state.step_count < len(plan):
            step = plan[state.step_count]
            return {"thought": step["thought"], "action": step["action"], "args": step["args"]}
        return {"finish": True, "final_answer": task.reference.oracle_final_answer}

    lg_agent = LangGraphReActAdapter(policy_fn=simple_react_policy, agent_name="langgraph-oracle")
    scheduler = EvaluationScheduler(cfg)
    from agentbench.schemas.task import load_tasks_from_dir

    smoke_tasks = load_tasks_from_dir(cfg.tasks_dir, suite="smoke")
    lg_summary, _ = await scheduler.run_suite(
        tasks=smoke_tasks,
        agent=lg_agent,
        suite_name="smoke",
        trials_per_task=2,
        concurrency=8,
        run_id="run_lg_base",
    )
    assert lg_summary.overall_pass_rate == 1.0
    assert lg_summary.env_zero_drift_verified is True

    # 2. Test FastAPI endpoints end-to-end via ASGITransport
    app = create_app(cfg)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r_index = await client.get("/")
        assert r_index.status_code == 200
        assert "AgentBench-Lite" in r_index.text

        r_tasks = await client.get("/api/tasks?suite=smoke")
        assert r_tasks.status_code == 200
        assert r_tasks.json()["total"] == 9

        # Trigger candidate regressed run via POST /api/runs
        r_trigger = await client.post(
            "/api/runs",
            json={"suite": "smoke", "agent": "candidate_regressed", "trials_per_task": 1, "concurrency": 8},
        )
        assert r_trigger.status_code == 200
        cand_run_id = r_trigger.json()["run_id"]

        # Fetch trials
        r_trials = await client.get(f"/api/runs/{cand_run_id}/trials")
        assert r_trials.status_code == 200
        assert r_trials.json()["total"] == 9

        # Run Paired Bootstrap Gate via POST /api/gate
        r_gate = await client.post(
            "/api/gate",
            json={"baseline_run_id": "run_lg_base", "candidate_run_id": cand_run_id, "max_allowed_drop": 0.04},
        )
        assert r_gate.status_code == 200
        assert r_gate.json()["verdict"] in ("PASS", "WARN_PASS", "BLOCK")
