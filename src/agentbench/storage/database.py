"""Async SQLite (WAL) Storage Repository for Runs, Trials, Traces, and CI Gate Verdicts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import aiosqlite

from agentbench.schemas.report import (
    BootstrapGateVerdict,
    EvaluationRunSummary,
    TrialEvaluation,
)


SCHEMA_DDL = """
PRAGMA journal_mode=WAL;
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
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    scenario TEXT NOT NULL,
    trial_index INTEGER NOT NULL,
    passed INTEGER NOT NULL,
    composite_score REAL NOT NULL,
    short_circuit_layer TEXT,
    first_error_step INTEGER,
    first_error_category TEXT,
    evaluation_json TEXT NOT NULL,
    FOREIGN KEY(run_id) REFERENCES eval_runs(run_id)
);
CREATE INDEX IF NOT EXISTS idx_trials_run ON trial_evaluations(run_id);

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


class ResultRepository:
    """Async repository storing structured Harness runs and trial diagnostics."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._initialized = False

    async def init_db(self) -> None:
        if self._initialized and self.db_path.exists():
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(str(self.db_path)) as db:
            await db.executescript(SCHEMA_DDL)
            await db.commit()
        self._initialized = True

    async def save_run(
        self,
        summary: EvaluationRunSummary,
        trials: list[TrialEvaluation],
    ) -> None:
        await self.init_db()
        async with aiosqlite.connect(str(self.db_path)) as db:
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
            await db.execute("DELETE FROM trial_evaluations WHERE run_id = ?", (summary.run_id,))
            await db.executemany(
                """
                INSERT INTO trial_evaluations
                (run_id, task_id, scenario, trial_index, passed, composite_score,
                 short_circuit_layer, first_error_step, first_error_category, evaluation_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        json.dumps(t.model_dump(mode="json"), ensure_ascii=False),
                    )
                    for t in trials
                ],
            )
            await db.commit()

    async def list_runs(self, limit: int = 50) -> list[EvaluationRunSummary]:
        await self.init_db()
        async with aiosqlite.connect(str(self.db_path)) as db:
            cursor = await db.execute(
                "SELECT summary_json FROM eval_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            )
            rows = await cursor.fetchall()
            return [EvaluationRunSummary.model_validate_json(r[0]) for r in rows]

    async def get_run(self, run_id: str) -> EvaluationRunSummary | None:
        await self.init_db()
        async with aiosqlite.connect(str(self.db_path)) as db:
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

        async with aiosqlite.connect(str(self.db_path)) as db:
            cursor = await db.execute(query, params)
            rows = await cursor.fetchall()
            return [TrialEvaluation.model_validate_json(r[0]) for r in rows]

    async def save_gate_verdict(self, verdict: BootstrapGateVerdict) -> None:
        await self.init_db()
        async with aiosqlite.connect(str(self.db_path)) as db:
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
        async with aiosqlite.connect(str(self.db_path)) as db:
            cursor = await db.execute(
                "SELECT verdict_json FROM gate_verdicts ORDER BY id DESC LIMIT ?", (limit,)
            )
            rows = await cursor.fetchall()
            return [BootstrapGateVerdict.model_validate_json(r[0]) for r in rows]
