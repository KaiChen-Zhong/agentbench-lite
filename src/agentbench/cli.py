"""Production CLI (`agentbench`) for Suites, Checkpoint/Resume Runs, Redis Workers, Calibration, Flywheel & Gate."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from agentbench.api.app import create_app
from agentbench.config import HarnessConfig
from agentbench.flywheel import TraceToTaskFlywheel
from agentbench.graders.judge_calibration import run_judge_calibration
from agentbench.metrics.bootstrap_gate import evaluate_paired_bootstrap_gate
from agentbench.runner import create_agent_adapter
from agentbench.sandbox import run_sandbox_security_probes
from agentbench.scheduler import DistributedEvalWorker, EvaluationScheduler, RedisStreamWorkQueue
from agentbench.schemas.task import load_tasks_from_dir
from agentbench.storage import ResultRepository


app = typer.Typer(
    name="agentbench",
    help="AgentBench-Lite v0.2: Production Multi-Scenario AI Agent Harness, Flywheel & Statistical CI Gate",
    add_completion=False,
)
console = Console()


@app.command("generate-tasks")
def cmd_generate_tasks(
    output_dir: Path | None = typer.Option(default=None, help="Target tasks directory"),
    smoke_count: int = typer.Option(default=50, help="Number of smoke suite tasks"),
    full_count: int = typer.Option(default=500, help="Number of full regression suite tasks"),
    robustness_count: int = typer.Option(default=30, help="Number of fault-injection tasks"),
) -> None:
    """Generate smoke, robustness, curated_hard (15 multi-file/red-team), and full YAML suites."""
    from agentbench.taskgen import generate_all_suites

    cfg = HarnessConfig()
    target = output_dir or cfg.tasks_dir
    counts = generate_all_suites(
        target_dir=target,
        smoke_count=smoke_count,
        full_count=full_count,
        robustness_count=robustness_count,
    )
    console.print(f"[bold green]Generated YAML task suites in {target}:[/bold green] {counts}")


@app.command("run")
def cmd_run(
    suite: str = typer.Option(default="smoke", help="Suite: smoke | curated_hard | robustness | full | flywheel_regressions"),
    agent: str = typer.Option(default="baseline_v1", help="Agent spec (e.g., openai:deepseek-chat or baseline_v1)"),
    concurrency: int = typer.Option(default=64, help="Concurrent sandbox workers"),
    trials: int = typer.Option(default=1, help="Trials per task for pass@k / pass^k"),
    run_id: str | None = typer.Option(default=None, help="Optional run_id (required for --resume)"),
    resume: bool = typer.Option(default=False, help="Resume from checkpointed trials of an interrupted run_id"),
) -> None:
    """Execute concurrent multi-scenario Agent evaluation run with crash-safe checkpointing."""
    cfg = HarnessConfig()
    tasks = load_tasks_from_dir(cfg.tasks_dir, suite=suite)
    if not tasks:
        console.print(f"[yellow]No tasks found for suite '{suite}'. Auto-generating default suites...[/yellow]")
        from agentbench.taskgen import generate_all_suites

        generate_all_suites(cfg.tasks_dir)
        tasks = load_tasks_from_dir(cfg.tasks_dir, suite=suite)

    adapter = create_agent_adapter(agent, cfg)
    scheduler = EvaluationScheduler(cfg)
    summary, _ = asyncio.run(
        scheduler.run_suite(
            tasks=tasks,
            agent=adapter,
            suite_name=suite,
            trials_per_task=trials,
            concurrency=concurrency,
            run_id=run_id,
            resume=resume,
            persist=True,
        )
    )

    table = Table(title=f"AgentBench-Lite Run Summary ({summary.run_id})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("Agent / Suite", f"{summary.agent_name} / {summary.suite}")
    table.add_row("Tasks × Trials", f"{summary.total_tasks} × {summary.trials_per_task} = {summary.total_trials}")
    table.add_row("Overall Pass Rate", f"{summary.overall_pass_rate:.2%}")
    table.add_row("Mean Composite Score", f"{summary.mean_composite_score:.4f}")
    if summary.pass_at_3 is not None and summary.pass_hat_3 is not None:
        table.add_row("pass@1 / pass@3 / pass^3", f"{summary.pass_at_1:.2%} / {summary.pass_at_3:.2%} / {summary.pass_hat_3:.2%}")
    if summary.mean_robustness_score is not None:
        table.add_row("Mean Robustness Score", f"{summary.mean_robustness_score:.4f}")
    table.add_row("LLM Judge Calls Saved", f"{summary.judge_calls_saved_ratio:.2%} ({summary.llm_judge_invoked_count}/{summary.total_trials} invoked)")
    table.add_row("Sandbox Reset (Avg / P99)", f"{summary.avg_sandbox_reset_ms:.2f}ms / {summary.p99_sandbox_reset_ms:.2f}ms")
    table.add_row("Zero Drift Verified", str(summary.env_zero_drift_verified))
    table.add_row("Wall-Clock Duration", f"{summary.wall_clock_sec:.2f}s (concurrency={summary.concurrency})")
    console.print(table)


@app.command("worker")
def cmd_worker(
    consumer: str = typer.Option(default="worker-01", help="Redis consumer name"),
    max_items: int | None = typer.Option(default=None, help="Optional max items before exit"),
    stale_reclaim_ms: int = typer.Option(default=30000, help="Idle ms before reclaiming dead worker trials"),
) -> None:
    """Start a horizontal distributed Eval Worker consuming from Redis Streams."""
    cfg = HarnessConfig()
    queue = RedisStreamWorkQueue(
        redis_url=cfg.redis_url,
        stream_key=cfg.redis_stream_key,
        consumer_group=cfg.redis_consumer_group,
    )
    worker = DistributedEvalWorker(cfg, queue=queue, consumer_name=consumer)
    console.print(f"[bold cyan]Starting DistributedEvalWorker '{consumer}' on {cfg.redis_url} ({cfg.redis_stream_key})...[/bold cyan]")
    processed = asyncio.run(worker.run_loop(max_items=max_items, stale_reclaim_ms=stale_reclaim_ms))
    console.print(f"[bold green]Worker '{consumer}' stopped cleanly after processing {processed} trials.[/bold green]")


@app.command("calibrate-judge")
def cmd_calibrate_judge(
    min_kappa: float = typer.Option(default=0.75, help="Minimum required Cohen's kappa for Judge release"),
) -> None:
    """Validate L4 LLM-as-a-Judge agreement against Human Golden Set (Cohen's kappa & Spearman rho)."""
    cfg = HarnessConfig()
    report = asyncio.run(run_judge_calibration(cfg, min_kappa_threshold=min_kappa))
    table = Table(title=f"LLM Judge Calibration Report ({report.judge_mode})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("Golden Set Size", str(report.golden_set_size))
    table.add_row("Binary Agreement", f"{report.binary_agreement:.2%}")
    table.add_row("Cohen's kappa (κ)", f"{report.cohens_kappa:.4f} (min={min_kappa})")
    table.add_row("Spearman rho (ρ)", f"{report.spearman_rho:.4f}")
    table.add_row("MAE", f"{report.mean_absolute_error:.4f}")
    table.add_row("Position-Swap Consistency", f"{report.position_swap_consistency:.2%}")
    table.add_row("Confusion Matrix", str(report.confusion_matrix))
    table.add_row("Release Gate Verdict", "[green]PASS[/green]" if report.meets_release_gate else "[red]BLOCK[/red]")
    console.print(table)
    if not report.meets_release_gate:
        raise typer.Exit(code=1)


@app.command("flywheel")
def cmd_flywheel(
    run_id: str = typer.Option(..., help="Run ID to harvest failed traces from"),
) -> None:
    """Harvest failed trials from a run, redact PII/secrets, cluster root causes, and emit regression YAML tasks."""
    cfg = HarnessConfig()
    repo = ResultRepository(cfg.db_path)
    failed = asyncio.run(repo.get_trials(run_id=run_id, failed_only=True))
    tasks = {t.task_id: t for t in load_tasks_from_dir(cfg.tasks_dir)}
    fw = TraceToTaskFlywheel(cfg.tasks_dir / "flywheel_regressions")
    res = fw.harvest_failed_trials(failed, tasks)
    console.print(
        f"[bold green]Flywheel completed:[/bold green] scanned={res.failed_trials_scanned}, "
        f"clusters={res.unique_failure_clusters}, generated={res.tasks_generated}, skipped_dups={res.skipped_duplicates}"
    )
    if res.cluster_counts:
        console.print(f"Failure Clusters: {res.cluster_counts}")


@app.command("verify-security")
def cmd_verify_security() -> None:
    """Run 5-vector sandbox isolation & anti-escape verification suite."""
    cfg = HarnessConfig()
    checks = asyncio.run(run_sandbox_security_probes(cfg.workspace_dir / "_sec_probe"))
    table = Table(title="Sandbox Security & Escape Probe Report")
    table.add_column("Attack Vector", style="cyan")
    table.add_column("Result")
    table.add_column("Evidence")
    for c in checks:
        table.add_row(c.vector, "[green]BLOCKED ✓[/green]" if c.passed else "[red]VULNERABLE ✗[/red]", c.detail)
    console.print(table)
    if not all(c.passed for c in checks):
        raise typer.Exit(code=1)


@app.command("gate")
def cmd_gate(
    baseline: str = typer.Option(..., help="Baseline run_id"),
    candidate: str = typer.Option(..., help="Candidate PR run_id"),
    max_drop: float = typer.Option(default=0.04, help="Maximum tolerated pass-rate drop"),
    markdown_out: Path | None = typer.Option(default=None, help="Optional path to write PR Markdown comment"),
) -> None:
    """Run Paired Bootstrap Statistical CI Quality Gate (exits 1 on significant regression)."""
    cfg = HarnessConfig()
    repo = ResultRepository(cfg.db_path)

    async def _run_gate():
        b_run = await repo.get_run(baseline)
        c_run = await repo.get_run(candidate)
        if not b_run or not c_run:
            raise ValueError(f"Missing run in DB: baseline={bool(b_run)}, candidate={bool(c_run)}")
        c_trials = await repo.get_trials(candidate)
        v = evaluate_paired_bootstrap_gate(
            baseline_run_id=baseline,
            candidate_run_id=candidate,
            baseline_scores={t.task_id: t.pass_at_1 for t in b_run.task_summaries},
            candidate_scores={t.task_id: t.pass_at_1 for t in c_run.task_summaries},
            candidate_trials=c_trials,
            max_allowed_drop=max_drop,
            confidence_level=cfg.gate_confidence_level,
            num_resamples=cfg.gate_bootstrap_resamples,
        )
        await repo.save_gate_verdict(v)
        return v

    verdict = asyncio.run(_run_gate())
    color = {"PASS": "green", "WARN_PASS": "yellow", "BLOCK": "red"}[verdict.verdict]
    console.print(f"[bold {color}][CI GATE {verdict.verdict}][/bold {color}] {verdict.summary_message}")

    if markdown_out:
        reg_rows = "\n".join(
            f"| `{r['task_id']}` | {r['baseline']:.0%} | {r['candidate']:.0%} | {r['delta']:+.0%} |"
            for r in verdict.regressed_tasks[:10]
        )
        reg_section = (
            f"\n### Top Regressed Tasks\n| Task ID | Baseline | Candidate | Delta |\n|---|---|---|---|\n{reg_rows}\n"
            if reg_rows
            else ""
        )
        md = (
            f"## 🛡️ AgentBench-Lite CI Quality Gate: **{verdict.verdict}**\n\n"
            f"| Metric | Value |\n|---|---|\n"
            f"| **Baseline Run** | `{verdict.baseline_run_id}` (`{verdict.baseline_pass_rate:.2%}`) |\n"
            f"| **Candidate Run** | `{verdict.candidate_run_id}` (`{verdict.candidate_pass_rate:.2%}`) |\n"
            f"| **Observed Delta** | `{verdict.observed_delta:+.2%}` |\n"
            f"| **95% Paired Bootstrap CI** | `[{verdict.ci_lower:+.2%}, {verdict.ci_upper:+.2%}]` |\n"
            f"| **Degradation p-value** | `{verdict.p_value_degradation:.4f}` |\n"
            f"| **Redline Violations** | `{len(verdict.hard_redline_violations)}` |\n\n"
            f"> {verdict.summary_message}\n"
            f"{reg_section}"
        )
        markdown_out.write_text(md, encoding="utf-8")

    raise typer.Exit(code=verdict.exit_code)


@app.command("serve")
def cmd_serve(
    host: str = typer.Option(default="127.0.0.1"),
    port: int = typer.Option(default=8080),
) -> None:
    """Launch FastAPI + SSE + ECharts Evaluation Workbench."""
    cfg = HarnessConfig()
    uvicorn.run(create_app(cfg), host=host, port=port)


if __name__ == "__main__":
    app()
