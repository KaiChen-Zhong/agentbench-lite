"""Async SQLite (WAL + busy_timeout) Repository with Job Lifecycle & Incremental Checkpoint/Resume."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import aiosqlite

from agentbench.schemas.report import (
    BootstrapGateVerdict,
    EvaluationRunSummary,
    RunJobStatus,
    TrialEvaluation,
)


SCHEMA_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA busy_timeout=15000;

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    agent_name TEXT NOT NULL,
    suite TEXT NOT NULL,
    created_at TEXT NOT NULL,
    overall_pass_rate REAL NOT NULL,
    mean_composite_score REAL NOT NULL,
    wall_clock_sec REAL NOT NULL,
    summary_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trial_evaluations (
    run_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    scenario TEXT NOT NULL,
    trial_index INTEGER NOT NULL,
    passed INTEGER NOT NULL,
    composite_score REAL NOT NULL,
    short_circuit_layer TEXT,
    first_error_step INTEGER,
    first_error_category TEXT,
    trace_artifact_uri TEXT,
    evaluation_json TEXT NOT NULL,
    PRIMARY KEY (run_id, task_id, trial_index)
);
CREATE INDEX IF NOT EXISTS idx_trials_run ON trial_evaluations(run_id);

CREATE TABLE IF NOT EXISTS run_jobs (
    job_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    suite TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    status TEXT NOT NULL,
    total_trials INTEGER NOT NULL DEFAULT 0,
    completed_trials INTEGER NOT NULL DEFAULT 0,
    passed_trials INTEGER NOT NULL DEFAULT 0,
    failed_trials INTEGER NOT NULL DEFAULT 0,
    resumed_from_checkpoint INTEGER NOT NULL DEFAULT 0,
    current_task_id TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gate_verdicts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    baseline_run_id TEXT NOT NULL,
    candidate_run_id TEXT NOT NULL,
    verdict TEXT NOT NULL,
    observed_delta REAL NOT NULL,
    verdict_json TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

# Production PostgreSQL DDL reference for multi-node deployments
POSTGRES_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    agent_name TEXT NOT NULL,
    suite TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    overall_pass_rate DOUBLE PRECISION NOT NULL,
    mean_composite_score DOUBLE PRECISION NOT NULL,
    wall_clock_sec DOUBLE PRECISION NOT NULL,
    summary_json JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS trial_evaluations (
    run_id TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    task_id TEXT NOT NULL,
    scenario TEXT NOT NULL,
    trial_index INTEGER NOT NULL,
    passed BOOLEAN NOT NULL,
    composite_score DOUBLE PRECISION NOT NULL,
    short_circuit_layer TEXT,
    first_error_step INTEGER,
    first_error_category TEXT,
    trace_artifact_uri TEXT,
    evaluation_json JSONB NOT NULL,
    PRIMARY KEY (run_id, task_id, trial_index)
);
"""


class ResultRepository:
    """Async repository supporting incremental per-trial checkpointing, resume, and job status tracking."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._initialized = False

    def _connect(self):
        return aiosqlite.connect(str(self.db_path), timeout=30.0)

    async def init_db(self) -> None:
        if self._initialized and self.db_path.exists():
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with self._connect() as db:
            await db.executescript(SCHEMA_DDL)
            # Safe migration if older trial_evaluations table exists without trace_artifact_uri or unique key
            cur = await db.execute("PRAGMA table_info(trial_evaluations)")
            cols = {row[1] for row in await cur.fetchall()}
            if "trace_artifact_uri" not in cols:
                await db.execute("ALTER TABLE trial_evaluations ADD COLUMN trace_artifact_uri TEXT")
            await db.execute(
                """
                DELETE FROM trial_evaluations
                WHERE rowid NOT IN (
                    SELECT MAX(rowid) FROM trial_evaluations GROUP BY run_id, task_id, trial_index
                )
                """
            )
            await db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS uq_trials_run_task_idx ON trial_evaluations(run_id, task_id, trial_index)"
            )
            await db.commit()
        self._initialized = True

    async def save_single_trial(self, trial: TrialEvaluation) -> None:
        """Atomically checkpoint a single completed trial (enables crash-safe Checkpoint/Resume)."""
        await self.init_db()
        async with self._connect() as db:
            await db.execute("PRAGMA busy_timeout=15000")
            await db.execute(
                """
                INSERT OR REPLACE INTO trial_evaluations
                (run_id, task_id, scenario, trial_index, passed, composite_score,
                 short_circuit_layer, first_error_step, first_error_category, trace_artifact_uri, evaluation_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trial.run_id,
                    trial.task_id,
                    trial.scenario,
                    trial.trial_index,
                    1 if trial.passed else 0,
                    trial.composite_score,
                    trial.short_circuit_layer,
                    trial.trajectory_diagnostics.first_error_step,
                    trial.trajectory_diagnostics.first_error_category,
                    trial.trace_artifact_uri,
                    json.dumps(trial.model_dump(mode="json"), ensure_ascii=False),
                ),
            )
            await db.commit()

    async def get_completed_trial_keys(self, run_id: str) -> set[tuple[str, int]]:
        """Return set of `(task_id, trial_index)` already checkpointed for `run_id`."""
        await self.init_db()
        async with self._connect() as db:
            cur = await db.execute(
                "SELECT task_id, trial_index FROM trial_evaluations WHERE run_id = ?",
                (run_id,),
            )
            rows = await cur.fetchall()
            return {(str(r[0]), int(r[1])) for r in rows}

    async def save_run(
        self,
        summary: EvaluationRunSummary,
        trials: list[TrialEvaluation],
    ) -> None:
        await self.init_db()
        async with self._connect() as db:
            await db.execute("PRAGMA busy_timeout=15000")
            await db.execute(
                """
                INSERT OR REPLACE INTO eval_runs
                (run_id, agent_name, suite, created_at, overall_pass_rate, mean_composite_score, wall_clock_sec, summary_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    summary.run_id,
                    summary.agent_name,
                    summary.suite,
                    summary.created_at,
                    summary.overall_pass_rate,
                    summary.mean_composite_score,
                    summary.wall_clock_sec,
                    json.dumps(summary.model_dump(mode="json"), ensure_ascii=False),
                ),
            )
            await db.executemany(
                """
                INSERT OR REPLACE INTO trial_evaluations
                (run_id, task_id, scenario, trial_index, passed, composite_score,
                 short_circuit_layer, first_error_step, first_error_category, trace_artifact_uri, evaluation_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        t.run_id,
                        t.task_id,
                        t.scenario,
                        t.trial_index,
                        1 if t.passed else 0,
                        t.composite_score,
                        t.short_circuit_layer,
                        t.trajectory_diagnostics.first_error_step,
                        t.trajectory_diagnostics.first_error_category,
                        t.trace_artifact_uri,
                        json.dumps(t.model_dump(mode="json"), ensure_ascii=False),
                    )
                    for t in trials
                ],
            )
            await db.commit()

    async def upsert_job(self, job: RunJobStatus) -> None:
        await self.init_db()
        async with self._connect() as db:
            await db.execute("PRAGMA busy_timeout=15000")
            await db.execute(
                """
                INSERT OR REPLACE INTO run_jobs
                (job_id, run_id, suite, agent_name, status, total_trials, completed_trials,
                 passed_trials, failed_trials, resumed_from_checkpoint, current_task_id,
                 error_message, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.job_id,
                    job.run_id,
                    job.suite,
                    job.agent_name,
                    job.status,
                    job.total_trials,
                    job.completed_trials,
                    job.passed_trials,
                    job.failed_trials,
                    job.resumed_from_checkpoint,
                    job.current_task_id,
                    job.error_message,
                    job.created_at,
                    job.updated_at,
                ),
            )
            await db.commit()

    async def get_job(self, job_id: str) -> RunJobStatus | None:
        await self.init_db()
        async with self._connect() as db:
            cur = await db.execute(
                """
                SELECT job_id, run_id, suite, agent_name, status, total_trials, completed_trials,
                       passed_trials, failed_trials, resumed_from_checkpoint, current_task_id,
                       error_message, created_at, updated_at
                FROM run_jobs WHERE job_id = ?
                """,
                (job_id,),
            )
            r = await cur.fetchone()
            if not r:
                return None
            return RunJobStatus(
                job_id=r[0],
                run_id=r[1],
                suite=r[2],
                agent_name=r[3],
                status=r[4],
                total_trials=r[5],
                completed_trials=r[6],
                passed_trials=r[7],
                failed_trials=r[8],
                resumed_from_checkpoint=r[9],
                current_task_id=r[10],
                error_message=r[11],
                created_at=r[12],
                updated_at=r[13],
            )

    async def list_jobs(self, limit: int = 30) -> list[RunJobStatus]:
        await self.init_db()
        async with self._connect() as db:
            cur = await db.execute(
                """
                SELECT job_id, run_id, suite, agent_name, status, total_trials, completed_trials,
                       passed_trials, failed_trials, resumed_from_checkpoint, current_task_id,
                       error_message, created_at, updated_at
                FROM run_jobs ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            )
            rows = await cur.fetchall()
            return [
                RunJobStatus(
                    job_id=r[0],
                    run_id=r[1],
                    suite=r[2],
                    agent_name=r[3],
                    status=r[4],
                    total_trials=r[5],
                    completed_trials=r[6],
                    passed_trials=r[7],
                    failed_trials=r[8],
                    resumed_from_checkpoint=r[9],
                    current_task_id=r[10],
                    error_message=r[11],
                    created_at=r[12],
                    updated_at=r[13],
                )
                for r in rows
            ]

    async def list_runs(self, limit: int = 50) -> list[EvaluationRunSummary]:
        await self.init_db()
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT summary_json FROM eval_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
            rows = await cursor.fetchall()
            return [EvaluationRunSummary.model_validate_json(r[0]) for r in rows]

    async def get_run(self, run_id: str) -> EvaluationRunSummary | None:
        await self.init_db()
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT summary_json FROM eval_runs WHERE run_id = ?", (run_id,)
            )
            row = await cursor.fetchone()
            return EvaluationRunSummary.model_validate_json(row[0]) if row else None

    async def get_trials(
        self,
        run_id: str,
        task_id: str | None = None,
        failed_only: bool = False,
    ) -> list[TrialEvaluation]:
        await self.init_db()
        query = "SELECT evaluation_json FROM trial_evaluations WHERE run_id = ?"
        params: list[Any] = [run_id]
        if task_id:
            query += " AND task_id = ?"
            params.append(task_id)
        if failed_only:
            query += " AND passed = 0"
        query += " ORDER BY task_id, trial_index"

        async with self._connect() as db:
            cursor = await db.execute(query, params)
            rows = await cursor.fetchall()
            return [TrialEvaluation.model_validate_json(r[0]) for r in rows]

    async def save_gate_verdict(self, verdict: BootstrapGateVerdict) -> None:
        await self.init_db()
        async with self._connect() as db:
            await db.execute(
                """
                INSERT INTO gate_verdicts (baseline_run_id, candidate_run_id, verdict, observed_delta, verdict_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    verdict.baseline_run_id,
                    verdict.candidate_run_id,
                    verdict.verdict,
                    verdict.observed_delta,
                    json.dumps(verdict.model_dump(mode="json"), ensure_ascii=False),
                ),
            )
            await db.commit()

    async def list_gate_verdicts(self, limit: int = 20) -> list[BootstrapGateVerdict]:
        await self.init_db()
        async with self._connect() as db:
            cursor = await db.execute(
                "SELECT verdict_json FROM gate_verdicts ORDER BY id DESC LIMIT ?", (limit,)
            )
            rows = await cursor.fetchall()
            return [BootstrapGateVerdict.model_validate_json(r[0]) for r in rows]
