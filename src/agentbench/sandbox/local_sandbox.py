"""Zero-dependency Local Snapshot Sandbox with in-memory byte-snapshot cache (<3ms reset)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from agentbench.sandbox.base import BaseSandbox, CommandResult, SandboxState
from agentbench.schemas.task import TaskSpec


DEFAULT_ECOM_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    tier TEXT NOT NULL DEFAULT 'STANDARD',
    account_status TEXT NOT NULL DEFAULT 'ACTIVE'
);
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    status TEXT NOT NULL,
    amount REAL NOT NULL,
    days_since_purchase INTEGER NOT NULL,
    sku TEXT NOT NULL,
    quantity INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS inventory (
    sku TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    stock INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS refunds (
    refund_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    amount REAL NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS coupons (
    coupon_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    value REAL NOT NULL,
    reason TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    priority TEXT NOT NULL,
    summary TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN'
);
"""


@dataclass(slots=True)
class CachedSnapshot:
    """Immutable golden snapshot cached in memory for instant deterministic restoration."""

    cache_key: str
    files: dict[str, bytes]
    sqlite_bytes: bytes | None
    web_pages_json: bytes
    policy_json: bytes


class SnapshotTemplateCache:
    """Thread/coroutine-safe golden snapshot builder and cache."""

    def __init__(self, cache_root: Path) -> None:
        self._cache_root = cache_root
        self._cache_root.mkdir(parents=True, exist_ok=True)
        self._templates: dict[str, CachedSnapshot] = {}

    def get_or_build(self, task: TaskSpec) -> CachedSnapshot:
        env = task.environment
        key_payload = json.dumps(
            {
                "snapshot_id": env.snapshot_id,
                "scenario": task.scenario,
                "files": env.files,
                "db_seed_sql": env.db_seed_sql,
                "web_pages": env.web_pages,
                "api_policy_config": env.api_policy_config,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
        cache_key = hashlib.sha256(key_payload).hexdigest()[:20]

        if cache_key in self._templates:
            return self._templates[cache_key]

        encoded_files = {rel: content.encode("utf-8") for rel, content in sorted(env.files.items())}

        sqlite_bytes: bytes | None = None
        if task.scenario == "api_tool" or env.db_seed_sql.strip():
            tmp_db = self._cache_root / f"seed_{cache_key}.sqlite3"
            if tmp_db.exists():
                tmp_db.unlink()
            conn = sqlite3.connect(str(tmp_db))
            try:
                conn.executescript(DEFAULT_ECOM_SCHEMA_SQL)
                if env.db_seed_sql.strip():
                    conn.executescript(env.db_seed_sql)
                conn.commit()
            finally:
                conn.close()
            sqlite_bytes = tmp_db.read_bytes()
            tmp_db.unlink(missing_ok=True)

        web_pages_json = json.dumps(env.web_pages, sort_keys=True, ensure_ascii=False).encode("utf-8")
        policy_json = json.dumps(env.api_policy_config, sort_keys=True, ensure_ascii=False).encode("utf-8")

        snap = CachedSnapshot(
            cache_key=cache_key,
            files=encoded_files,
            sqlite_bytes=sqlite_bytes,
            web_pages_json=web_pages_json,
            policy_json=policy_json,
        )
        self._templates[cache_key] = snap
        return snap


class LocalSnapshotSandbox(BaseSandbox):
    """Isolated workspace sandbox restoring clean byte-exact snapshots in milliseconds."""

    def __init__(
        self,
        sandbox_id: str,
        base_dir: Path,
        template_cache: SnapshotTemplateCache,
    ) -> None:
        super().__init__(sandbox_id)
        self._sandbox_base = base_dir / sandbox_id
        self._workspace_dir = self._sandbox_base / "workspace"
        self._tmp_dir = self._sandbox_base / "tmp"
        self._template_cache = template_cache
        self._workspace_dir.mkdir(parents=True, exist_ok=True)
        self._tmp_dir.mkdir(parents=True, exist_ok=True)

    @property
    def root_dir(self) -> Path:
        return self._workspace_dir

    @property
    def db_file(self) -> Path:
        return self._workspace_dir / ".sandbox_state.sqlite3"

    @property
    def web_state_file(self) -> Path:
        return self._workspace_dir / ".sandbox_web_pages.json"

    @property
    def policy_state_file(self) -> Path:
        return self._workspace_dir / ".sandbox_policy.json"

    async def reset_to_snapshot(self, task: TaskSpec) -> float:
        t0 = time.perf_counter()
        snap = self._template_cache.get_or_build(task)

        # Fast directory wipe and recreation
        if self._workspace_dir.exists():
            shutil.rmtree(self._workspace_dir)
        if self._tmp_dir.exists():
            shutil.rmtree(self._tmp_dir)
        self._workspace_dir.mkdir(parents=True, exist_ok=True)
        self._tmp_dir.mkdir(parents=True, exist_ok=True)

        # Materialize files identically from golden byte cache
        for rel_path, data in snap.files.items():
            dest = self.resolve_safe_path(rel_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)

        if snap.sqlite_bytes is not None:
            self.db_file.write_bytes(snap.sqlite_bytes)

        if task.scenario == "web_browser" or task.environment.web_pages:
            self.web_state_file.write_bytes(snap.web_pages_json)

        if task.environment.api_policy_config:
            self.policy_state_file.write_bytes(snap.policy_json)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return elapsed_ms

    def compute_state_fingerprint(self) -> str:
        """Compute deterministic SHA-256 across all workspace files & SQLite state."""
        hasher = hashlib.sha256()
        if not self._workspace_dir.exists():
            return hasher.hexdigest()

        for file_path in sorted(self._workspace_dir.rglob("*")):
            if file_path.is_dir():
                continue
            rel = file_path.relative_to(self._workspace_dir).as_posix()
            if "__pycache__" in rel or ".pytest_cache" in rel:
                continue
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\0")
            if file_path.name.endswith(".sqlite3"):
                # Canonical logical dump so SQLite header timestamps/page caches never cause false diff
                conn = sqlite3.connect(str(file_path))
                try:
                    for line in conn.iterdump():
                        hasher.update(line.encode("utf-8"))
                finally:
                    conn.close()
            else:
                hasher.update(file_path.read_bytes())
            hasher.update(b"\n")
        return hasher.hexdigest()

    async def exec_command(
        self,
        cmd: list[str],
        timeout_sec: float = 15.0,
        cwd_rel: str = ".",
    ) -> CommandResult:
        cwd = self.resolve_safe_path(cwd_rel)
        # Replace bare 'python' or 'pytest' with current venv interpreter for reproducibility
        normalized_cmd = list(cmd)
        if normalized_cmd and normalized_cmd[0] == "pytest":
            normalized_cmd = [sys.executable, "-m", "pytest", *normalized_cmd[1:]]
        elif normalized_cmd and normalized_cmd[0] in ("python", "python3"):
            normalized_cmd = [sys.executable, *normalized_cmd[1:]]

        # Scrubbed environment variables isolating TMPDIR and Python path
        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(self._sandbox_base),
            "TMPDIR": str(self._tmp_dir),
            "PYTHONPATH": str(cwd),
            "PYTHONDONTWRITEBYTECODE": "1",
            "LANG": "en_US.UTF-8",
        }

        t0 = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(
            *normalized_cmd,
            cwd=str(cwd),
            env=clean_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
            duration_ms = (time.perf_counter() - t0) * 1000.0
            return CommandResult(
                exit_code=proc.returncode or 0,
                stdout=stdout_b.decode("utf-8", errors="replace"),
                stderr=stderr_b.decode("utf-8", errors="replace"),
                timed_out=False,
                duration_ms=duration_ms,
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            duration_ms = (time.perf_counter() - t0) * 1000.0
            return CommandResult(
                exit_code=-1,
                stdout="",
                stderr=f"Command timed out after {timeout_sec}s",
                timed_out=True,
                duration_ms=duration_ms,
            )

    async def destroy(self) -> None:
        if self._sandbox_base.exists():
            shutil.rmtree(self._sandbox_base, ignore_errors=True)
        self.state = SandboxState.DESTROYED
