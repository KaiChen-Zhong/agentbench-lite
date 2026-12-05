"""Command-Line Interface (`agentbench`) for Task Generation, Evaluation, CI Gate, and Web Server."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from agentbench.api.app import create_app
from agentbench.config import HarnessConfig
from agentbench.metrics.bootstrap_gate import evaluate_paired_bootstrap_gate
from agentbench.runner import create_agent_adapter
from agentbench.scheduler import EvaluationScheduler
from agentbench.schemas.task import load_tasks_from_dir
from agentbench.storage import ResultRepository


app = typer.Typer(
    name="agentbench",
    help="AgentBench-Lite: Multi-Scenario AI Agent Evaluation Harness & Statistical CI Gate",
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
    """Generate deterministic Coding, API Tool, and Web DOM YAML task suites."""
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
    suite: str = typer.Option(default="smoke", help="Suite name: smoke | full | robustness"),
    agent: str = typer.Option(default="baseline_v1", help="Agent adapter or sim profile"),
    concurrency: int = typer.Option(default=64, help="Concurrent sandbox workers"),
    trials: int = typer.Option(default=1, help="Trials per task for pass@k / pass^k"),
    run_id: str | None = typer.Option(default=None, help="Optional custom run_id"),
) -> None:
    """Execute concurrent multi-scenario Agent evaluation run."""
    cfg = HarnessConfig()
    tasks = load_tasks_from_dir(cfg.tasks_dir, suite=suite)
    if not tasks:
        console.print(
            f"[yellow]No tasks found for suite '{suite}' in {cfg.tasks_dir}. Auto-generating suites...[/yellow]"
        )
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
        md = (
            f"## 🛡️ AgentBench-Lite CI Quality Gate: **{verdict.verdict}**\n\n"
            f"- **Baseline Run**: `{verdict.baseline_run_id}` ({verdict.baseline_pass_rate:.2%})\n"
            f"- **Candidate Run**: `{verdict.candidate_run_id}` ({verdict.candidate_pass_rate:.2%})\n"
            f"- **Observed Delta**: `{verdict.observed_delta:+.2%}` (95% Paired Bootstrap CI: `[{verdict.ci_lower:+.2%}, {verdict.ci_upper:+.2%}]`)\n"
            f"- **Degradation p-value**: `{verdict.p_value_degradation:.4f}`\n"
            f"- **Summary**: {verdict.summary_message}\n"
        )
        markdown_out.write_text(md, encoding="utf-8")

    raise typer.Exit(code=verdict.exit_code)


@app.command("serve")
def cmd_serve(
    host: str = typer.Option(default="127.0.0.1"),
    port: int = typer.Option(default=8080),
) -> None:
    """Launch FastAPI + React/ECharts Evaluation Workbench."""
    cfg = HarnessConfig()
    uvicorn.run(create_app(cfg), host=host, port=port)


if __name__ == "__main__":
    app()
