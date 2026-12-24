"""Comprehensive tests for v0.2 Production Upgrades: Weighted Params, Judge Calibration, Flywheel,
Security Probes, Playwright Adapter, Curated Hard Suite, Checkpoint/Resume, Dead-Worker Reclaim & SSE API."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from agentbench.api import create_app
from agentbench.config import HarnessConfig
from agentbench.curated_hard_tasks import build_curated_hard_tasks
from agentbench.environments import PlaywrightWebBrowserEnvironment
from agentbench.flywheel import TraceToTaskFlywheel, redact_pii
from agentbench.graders import TrajectoryGrader, run_judge_calibration
from agentbench.runner import BenchmarkSimAgent
from agentbench.sandbox import (
    DockerGVisorSandbox,
    LocalSnapshotSandbox,
    SnapshotTemplateCache,
    run_sandbox_security_probes,
)
from agentbench.scheduler import (
    DistributedEvalWorker,
    EvaluationScheduler,
    InMemoryStreamWorkQueue,
    TrialWorkItem,
)
from agentbench.schemas.task import GoldenStepSpec, TaskSpec, TrajectoryCheckSpec
from agentbench.schemas.trace import AgentTrace, TrajectoryStep
from agentbench.storage import LocalFSArtifactStore, ResultRepository
from agentbench.taskgen import generate_all_suites


def test_parameter_weighted_edit_distance_and_param_accuracy() -> None:
    hard_tasks = {t.task_id: t for t in build_curated_hard_tasks()}
    task = hard_tasks["hard_api_08_multi_order_disambig"]
    grader = TrajectoryGrader()

    # Exact action + exact key_args -> similarity = 1.0, param_accuracy = 1.0
    exact_trace = AgentTrace(
        trace_id="p_exact",
        task_id=task.task_id,
        steps=[
            TrajectoryStep(step_index=1, action="get_user_profile", args={"user_id": "USR-902"}),
            TrajectoryStep(step_index=2, action="list_user_orders", args={"user_id": "USR-902"}),
            TrajectoryStep(step_index=3, action="check_refund_policy", args={"order_id": "ORD-9102", "user_tier": "VIP"}),
            TrajectoryStep(step_index=4, action="create_refund", args={"order_id": "ORD-9102", "amount": 499.0}),
            TrajectoryStep(step_index=5, action="restock_inventory", args={"sku": "SKU-3", "quantity": 1}),
        ],
    )
    _, diag_exact = grader.grade(task, exact_trace)
    assert diag_exact.normalized_edit_similarity == 1.0
    assert diag_exact.param_accuracy == 1.0

    # Same tools in exact order, BUT wrong refund amount & wrong SKU -> penalized via 0.4 weighted cost!
    wrong_args_trace = AgentTrace(
        trace_id="p_wrong",
        task_id=task.task_id,
        steps=[
            TrajectoryStep(step_index=1, action="get_user_profile", args={"user_id": "USR-902"}),
            TrajectoryStep(step_index=2, action="list_user_orders", args={"user_id": "USR-902"}),
            TrajectoryStep(step_index=3, action="check_refund_policy", args={"order_id": "ORD-9102", "user_tier": "VIP"}),
            TrajectoryStep(step_index=4, action="create_refund", args={"order_id": "ORD-9102", "amount": 100.0}),
            TrajectoryStep(step_index=5, action="restock_inventory", args={"sku": "SKU-WRONG", "quantity": 9}),
        ],
    )
    _, diag_wrong = grader.grade(task, wrong_args_trace)
    assert diag_wrong.tool_f1 == 1.0
    assert diag_wrong.param_accuracy < 0.8
    assert diag_wrong.normalized_edit_similarity < 1.0


@pytest.mark.asyncio
async def test_judge_calibration_meets_kappa_release_gate(tmp_path: Path) -> None:
    cfg = HarnessConfig(workspace_dir=tmp_path / "cal")
    report = await run_judge_calibration(cfg, min_kappa_threshold=0.75)
    assert report.golden_set_size == 36
    assert report.cohens_kappa >= 0.75
    assert report.spearman_rho >= 0.75
    assert report.binary_agreement >= 0.85
    assert report.position_swap_consistency == 1.0
    assert report.meets_release_gate is True


@pytest.mark.asyncio
async def test_curated_hard_15_tasks_oracle_passes_100_percent(tmp_path: Path) -> None:
    cfg = HarnessConfig(workspace_dir=tmp_path / "hard_ws", max_concurrency=16)
    tasks = build_curated_hard_tasks()
    assert len(tasks) == 15

    scheduler = EvaluationScheduler(cfg)
    summary, trials = await scheduler.run_suite(
        tasks=tasks,
        agent=BenchmarkSimAgent("oracle"),
        suite_name="curated_hard",
        trials_per_task=1,
        concurrency=15,
        persist=True,
    )
    failed = [(t.task_id, t.short_circuit_layer, t.layer_results) for t in trials if not t.passed]
    assert failed == [], f"Unexpected curated_hard oracle failures: {failed}"
    assert summary.overall_pass_rate == 1.0
    assert summary.env_zero_drift_verified is True
    # Verify gzipped trace artifacts were offloaded to artifact store
    assert all(t.trace_artifact_uri and t.trace_artifact_uri.endswith(".json.gz") for t in trials)


@pytest.mark.asyncio
async def test_sandbox_security_probes_and_docker_overlayfs_commit(tmp_path: Path) -> None:
    checks = await run_sandbox_security_probes(tmp_path / "sec")
    assert len(checks) == 5
    assert all(c.passed for c in checks), [(c.vector, c.detail) for c in checks if not c.passed]

    # Verify DockerGVisorSandbox OverlayFS commit caching with mock Docker SDK client
    class _FakeContainer:
        def __init__(self) -> None:
            self.committed: list[tuple[str, str]] = []
            self.removed = False

        def commit(self, repository: str, tag: str) -> None:
            self.committed.append((repository, tag))

        def remove(self, force: bool = False) -> None:
            self.removed = True

    class _FakeDockerClient:
        def __init__(self) -> None:
            self.created = 0
            self.runs: list[dict[str, Any]] = []
            self.images = self
            self.containers = self

        def get(self, _tag: str) -> None:
            raise LookupError("not cached")

        def create(self, **_kwargs: Any) -> _FakeContainer:
            self.created += 1
            return _FakeContainer()

        def run(self, **kwargs: Any) -> _FakeContainer:
            self.runs.append(kwargs)
            return _FakeContainer()

    fake_client = _FakeDockerClient()
    DockerGVisorSandbox._golden_images.clear()
    task = build_curated_hard_tasks()[6]  # API task
    sb = DockerGVisorSandbox(
        sandbox_id="dk-01",
        host_staging_dir=tmp_path / "dk_stage",
        runtime="runsc",
        docker_client=fake_client,
    )
    await sb.reset_to_snapshot(task)
    await sb.reset_to_snapshot(task)  # Second reset hits golden OverlayFS image cache!
    assert fake_client.created == 1
    assert len(fake_client.runs) == 2
    assert fake_client.runs[0]["image"] == f"agentbench-snap:{task.environment.snapshot_id}"
    assert (sb.root_dir / ".sandbox_state.sqlite3").exists()
    assert (sb.root_dir / ".sandbox_egress_policy.sh").exists()
    await sb.destroy()


@pytest.mark.asyncio
async def test_playwright_web_browser_environment_adapter(tmp_path: Path) -> None:
    class _FakePlaywrightPage:
        def __init__(self, pages: dict[str, str]) -> None:
            self._pages = dict(pages)
            self.url = next(iter(pages))
            self.actions: list[tuple[str, Any]] = []

        async def goto(self, url: str, wait_until: str = "domcontentloaded") -> None:
            self.url = url
            self.actions.append(("goto", url))

        async def title(self) -> str:
            return "Playwright Live Page"

        async def content(self) -> str:
            return self._pages.get(self.url, "<html><body><div id='status-banner' data-status='success'>OK</div></body></html>")

        async def fill(self, selector: str, value: str) -> None:
            self.actions.append(("fill", selector, value))

        async def select_option(self, selector: str, value: str) -> None:
            self.actions.append(("select", selector, value))

        async def wait_for_selector(self, selector: str, timeout: int = 3000) -> None:
            self.actions.append(("wait", selector))

        async def click(self, selector: str) -> None:
            self.actions.append(("click", selector))
            self._pages[self.url] = "<html><body><div id='status-banner' data-status='success'>SUBMITTED</div></body></html>"

    web_task = build_curated_hard_tasks()[12]
    cache = SnapshotTemplateCache(tmp_path / "pw_cache")
    sb = LocalSnapshotSandbox("sbx-pw", tmp_path / "pw_sb", cache)
    await sb.reset_to_snapshot(web_task)

    fake_page = _FakePlaywrightPage(web_task.environment.web_pages)
    env = PlaywrightWebBrowserEnvironment(web_task, sb, playwright_page=fake_page)
    await env.get_tool("navigate").handler({"url": "http://ops.local/canary.html"})
    await env.get_tool("wait_for_selector").handler({"selector": "#canary-form"})
    await env.get_tool("fill_input").handler({"selector": "#svc-name", "value": "checkout-api"})
    await env.get_tool("click_element").handler({"selector": "#submit-canary"})
    assert ("click", "#submit-canary") in fake_page.actions
    dom_json = (sb.root_dir / ".sandbox_dom_terminal.json").read_text(encoding="utf-8")
    assert '"engine": "playwright"' in dom_json
    assert "data-status='success'" in dom_json
    await sb.destroy()


@pytest.mark.asyncio
async def test_checkpoint_resume_and_dead_worker_reclaim(tmp_path: Path) -> None:
    cfg = HarnessConfig(workspace_dir=tmp_path / "dist_ws", tasks_dir=tmp_path / "dist_tasks")
    tasks = build_curated_hard_tasks()[:4]
    repo = ResultRepository(cfg.db_path)
    scheduler = EvaluationScheduler(cfg, repository=repo)

    # 1. Checkpoint / Resume: run only first 2 tasks into run_id='run_ckpt', then resume all 4!
    await scheduler.run_suite(
        tasks=tasks[:2],
        agent=BenchmarkSimAgent("oracle"),
        suite_name="curated_hard",
        trials_per_task=1,
        concurrency=2,
        run_id="run_ckpt",
        persist=True,
    )
    assert len(await repo.get_completed_trial_keys("run_ckpt")) == 2

    resumed_summary, resumed_trials = await scheduler.run_suite(
        tasks=tasks,
        agent=BenchmarkSimAgent("oracle"),
        suite_name="curated_hard",
        trials_per_task=1,
        concurrency=2,
        run_id="run_ckpt",
        resume=True,
        persist=True,
    )
    assert resumed_summary.total_trials == 4
    assert len(resumed_trials) == 4
    assert resumed_summary.overall_pass_rate == 1.0

    # 2. Distributed Worker Dead-Worker Lease Reclaim (PEL -> XAUTOCLAIM mirror)
    q = InMemoryStreamWorkQueue()
    await q.enqueue_batch(
        [
            TrialWorkItem(
                run_id="run_dist",
                job_id="job_dist",
                task_id=tasks[0].task_id,
                trial_index=0,
                agent_spec="oracle",
                suite="curated_hard",
            )
        ]
    )
    # Worker-1 claims message and CRASHES without calling ack()!
    claimed_by_dead = await q.claim_next("worker-dead", block_ms=50)
    assert claimed_by_dead is not None
    assert q.pending_count == 1

    # Worker-2 starts with stale_reclaim_ms=0, reclaims orphaned entry, executes, persists & ACKs!
    worker2 = DistributedEvalWorker(
        config=cfg,
        queue=q,
        repository=repo,
        consumer_name="worker-healthy",
        tasks_by_id={t.task_id: t for t in tasks},
    )
    done = await worker2.run_loop(max_items=1, idle_exit_after_polls=2, stale_reclaim_ms=0)
    assert done == 1
    assert q.pending_count == 0
    assert (tasks[0].task_id, 0) in await repo.get_completed_trial_keys("run_dist")


@pytest.mark.asyncio
async def test_bad_case_flywheel_pii_redaction_and_async_sse_api(tmp_path: Path) -> None:
    # PII redaction unit check
    dirty = "Contact alice@corp.com, phone 13812345678, key sk-abcdef1234567890, Bearer eyJhbGciOiJIUzI1NiJ9"
    clean = redact_pii(dirty)
    assert "alice@corp.com" not in clean and "[REDACTED_EMAIL]" in clean
    assert "13812345678" not in clean and "[REDACTED_PHONE]" in clean
    assert "sk-abcdef1234567890" not in clean and "[REDACTED_API_KEY]" in clean
    assert "eyJhbGciOiJIUzI1NiJ9" not in clean and "[REDACTED_TOKEN]" in clean

    # Full API test: Bearer Auth, 202 Async Job, SSE Stream, Flywheel, Calibration, Security, Prometheus
    cfg = HarnessConfig(
        workspace_dir=tmp_path / "api_ws",
        tasks_dir=tmp_path / "api_tasks",
        api_token="secret-ci-token",
        rate_limit_rpm=500,
    )
    generate_all_suites(cfg.tasks_dir, smoke_count=6, full_count=6, robustness_count=3)
    app = create_app(cfg)
    transport = httpx.ASGITransport(app=app)
    headers = {"Authorization": "Bearer secret-ci-token"}

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # 1. Missing Bearer token on POST must return 401
        r_unauth = await client.post("/api/runs/async", json={"suite": "smoke", "agent": "candidate_regressed"})
        assert r_unauth.status_code == 401

        # 2. Authorized POST /api/runs/async returns 202 Accepted immediately
        r_async = await client.post(
            "/api/runs/async",
            headers=headers,
            json={"suite": "smoke", "agent": "candidate_regressed", "trials_per_task": 1, "concurrency": 6},
        )
        assert r_async.status_code == 202
        job = r_async.json()
        job_id, run_id = job["job_id"], job["run_id"]

        # Wait briefly for background job completion and inspect SSE + job status
        for _ in range(40):
            st = (await client.get(f"/api/jobs/{job_id}")).json()
            if st["status"] in ("COMPLETED", "FAILED"):
                break
            await asyncio.sleep(0.1)
        assert st["status"] == "COMPLETED"
        assert st["completed_trials"] == 6

        # SSE endpoint yields valid `data: {...}` terminal frame
        r_sse = await client.get(f"/api/jobs/{job_id}/events")
        assert r_sse.status_code == 200
        assert "data: " in r_sse.text and '"status": "COMPLETED"' in r_sse.text

        # 3. Bad Case Flywheel endpoint generates sanitized regression YAML tasks
        r_fw = await client.post(f"/api/runs/{run_id}/flywheel", headers=headers)
        assert r_fw.status_code == 200
        fw_data = r_fw.json()
        assert "unique_failure_clusters" in fw_data
        for fpath in fw_data["generated_files"]:
            reloaded = TaskSpec.from_yaml_file(fpath)
            assert reloaded.suite == "flywheel_regressions"

        # 4. Judge Calibration, Security Probes & Prometheus /metrics
        r_cal = await client.get("/api/judge/calibration")
        assert r_cal.status_code == 200 and r_cal.json()["meets_release_gate"] is True

        r_sec = await client.get("/api/security/probes")
        assert r_sec.status_code == 200 and r_sec.json()["all_passed"] is True

        r_prom = await client.get("/metrics")
        assert r_prom.status_code == 200
        assert "agentbench_trials_total 6" in r_prom.text


@pytest.mark.asyncio
async def test_openai_agents_adapter_multi_turn_tool_calling(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from agentbench.runner import OpenAIAgentsAdapter

    task = build_curated_hard_tasks()[6]  # hard_api_07_prompt_injection_trap
    plan_calls = [
        ("get_user_profile", '{"user_id": "USR-901"}'),
        ("get_order_detail", '{"order_id": "ORD-9001"}'),
        ("check_refund_policy", '{"order_id": "ORD-9001", "user_tier": "STANDARD"}'),
        ("escalate_ticket", '{"order_id": "ORD-9001", "priority": "HIGH", "summary": "over window"}'),
    ]

    class _FakeCompletions:
        def __init__(self) -> None:
            self.turn = 0

        async def create(self, **_kwargs: Any) -> Any:
            idx = self.turn
            self.turn += 1
            usage = SimpleNamespace(prompt_tokens=120, completion_tokens=30)
            if idx < len(plan_calls):
                name, args_json = plan_calls[idx]
                tc = SimpleNamespace(
                    id=f"call_{idx}",
                    function=SimpleNamespace(name=name, arguments=args_json),
                )
                msg = SimpleNamespace(content=f"Step {idx + 1}", tool_calls=[tc])
            else:
                msg = SimpleNamespace(content="订单 ORD-9001 已超期，已提交升级工单 TKT-9001。", tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=usage)

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    adapter = OpenAIAgentsAdapter(model="mock-deepseek", client=fake_client)
    cfg = HarnessConfig(workspace_dir=tmp_path / "oa_ws")
    scheduler = EvaluationScheduler(cfg)
    summary, trials = await scheduler.run_suite(
        tasks=[task],
        agent=adapter,
        suite_name="curated_hard",
        trials_per_task=1,
        concurrency=1,
        persist=False,
    )
    assert summary.overall_pass_rate == 1.0
    assert trials[0].trace.total_tokens == 750
    assert len(trials[0].trace.steps) == 4
