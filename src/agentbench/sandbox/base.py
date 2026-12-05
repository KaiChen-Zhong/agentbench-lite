"""Abstract Sandbox lifecycle, snapshot fingerprinting, and async Sandbox Pool Manager."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import AsyncIterator

from agentbench.schemas.task import TaskSpec


class SandboxState(str, Enum):
    WARMING = "WARMING"
    READY = "READY"
    LEASED = "LEASED"
    EXECUTING = "EXECUTING"
    RESETTING = "RESETTING"
    TAINTED = "TAINTED"
    DESTROYED = "DESTROYED"


@dataclass(slots=True)
class CommandResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_ms: float = 0.0


class BaseSandbox(ABC):
    """Unified sandbox interface across Local CoW, Docker+gVisor, and K8s Job runtimes."""

    def __init__(self, sandbox_id: str) -> None:
        self.sandbox_id = sandbox_id
        self.state: SandboxState = SandboxState.WARMING
        self.lease_count: int = 0

    @property
    @abstractmethod
    def root_dir(self) -> Path:
        """Host/mounted workspace directory for current trial."""

    @abstractmethod
    async def reset_to_snapshot(self, task: TaskSpec) -> float:
        """Restore sandbox to exact initial snapshot for `task`; returns reset latency in ms."""

    @abstractmethod
    def compute_state_fingerprint(self) -> str:
        """Compute deterministic SHA-256 fingerprint of current filesystem + DB state."""

    @abstractmethod
    async def exec_command(
        self,
        cmd: list[str],
        timeout_sec: float = 15.0,
        cwd_rel: str = ".",
    ) -> CommandResult:
        """Execute a command confined inside the sandbox with timeout & resource limits."""

    @abstractmethod
    async def destroy(self) -> None:
        """Tear down underlying resources."""

    def resolve_safe_path(self, rel_path: str) -> Path:
        """Resolve relative path inside sandbox while strictly blocking path traversal."""
        cleaned = rel_path.lstrip("/")
        candidate = (self.root_dir / cleaned).resolve()
        root_resolved = self.root_dir.resolve()
        if candidate != root_resolved and root_resolved not in candidate.parents:
            raise PermissionError(f"Sandbox path escape blocked: '{rel_path}'")
        return candidate


class SandboxPoolManager:
    """Async pool managing reusable sandboxes with snapshot reset & zero-drift tracking."""

    def __init__(
        self,
        factory_fn,
        pool_size: int = 64,
    ) -> None:
        self._factory_fn = factory_fn
        self.pool_size = max(1, pool_size)
        self._available: asyncio.Queue[BaseSandbox] = asyncio.Queue(maxsize=self.pool_size)
        self._all_sandboxes: list[BaseSandbox] = []
        self._initialized = False
        self._lock = asyncio.Lock()
        self.reset_latencies_ms: list[float] = []

    async def initialize(self) -> None:
        async with self._lock:
            if self._initialized:
                return
            for idx in range(self.pool_size):
                sb: BaseSandbox = await self._factory_fn(f"sbx-{idx:03d}")
                sb.state = SandboxState.READY
                self._all_sandboxes.append(sb)
                await self._available.put(sb)
            self._initialized = True

    @asynccontextmanager
    async def lease(self, task: TaskSpec) -> AsyncIterator[tuple[BaseSandbox, float, str]]:
        """Lease a sandbox, reset it to task's clean snapshot, and yield (sandbox, reset_ms, initial_fp)."""
        if not self._initialized:
            await self.initialize()

        sb = await self._available.get()
        sb.state = SandboxState.RESETTING
        try:
            reset_ms = await sb.reset_to_snapshot(task)
            self.reset_latencies_ms.append(reset_ms)
            initial_fp = sb.compute_state_fingerprint()
            sb.state = SandboxState.LEASED
            sb.lease_count += 1
            yield sb, reset_ms, initial_fp
            sb.state = SandboxState.READY
            await self._available.put(sb)
        except Exception:
            sb.state = SandboxState.TAINTED
            await sb.destroy()
            replacement = await self._factory_fn(sb.sandbox_id)
            replacement.state = SandboxState.READY
            await self._available.put(replacement)
            raise

    async def shutdown(self) -> None:
        for sb in self._all_sandboxes:
            if sb.state != SandboxState.DESTROYED:
                await sb.destroy()
        self._all_sandboxes.clear()
        self._initialized = False
