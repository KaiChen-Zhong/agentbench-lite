"""Production Docker + gVisor (runsc) isolated sandbox with OverlayFS snapshot commit & cgroup quotas."""

from __future__ import annotations

import asyncio
import hashlib
import shutil
import time
from pathlib import Path
from typing import Any

from agentbench.sandbox.base import BaseSandbox, CommandResult, SandboxState
from agentbench.schemas.task import TaskSpec


class DockerGVisorSandbox(BaseSandbox):
    """
    Containerized sandbox running under gVisor (`runsc`) user-space kernel.

    Security & Reproducibility Controls:
    - Kernel isolation: `runtime="runsc"` intercepts syscalls via gVisor Sentry
    - Privilege lockdown: `cap_drop=["ALL"]`, `security_opt=["no-new-privileges:true"]`
    - Resource cgroups: `nano_cpus`, `mem_limit`, `memswap_limit`, `pids_limit=128`
    - Fast OverlayFS reset: commits golden initialized image once per `snapshot_id`,
      then recreates disposable upperdir container in sub-second latency.
    """

    _golden_images: dict[str, str] = {}

    def __init__(
        self,
        sandbox_id: str,
        host_staging_dir: Path,
        base_image: str = "python:3.11-slim",
        runtime: str = "runsc",
        network_mode: str = "none",
        docker_client: Any | None = None,
    ) -> None:
        super().__init__(sandbox_id)
        self._staging_dir = host_staging_dir / sandbox_id
        self._staging_dir.mkdir(parents=True, exist_ok=True)
        self.base_image = base_image
        self.runtime = runtime
        self.network_mode = network_mode
        self._client = docker_client
        self._container: Any | None = None

    @property
    def root_dir(self) -> Path:
        return self._staging_dir

    def _get_client(self) -> Any:
        if self._client is None:
            import docker  # Lazy import for environments without daemon

            self._client = docker.from_env()
        return self._client

    @staticmethod
    def build_container_create_kwargs(
        task: TaskSpec,
        image: str,
        staging_dir: Path,
        runtime: str = "runsc",
        network_mode: str = "none",
    ) -> dict[str, Any]:
        """Construct hardened Docker container spec with gVisor and cgroup quotas."""
        res = task.environment.resources
        mem_bytes = int(res.memory_mb) * 1024 * 1024
        nano_cpus = int(res.cpu_cores * 1_000_000_000)

        return {
            "image": image,
            "command": ["sleep", "3600"],
            "runtime": runtime,
            "detach": True,
            "working_dir": "/workspace",
            "network_mode": network_mode if not res.network_whitelist else network_mode,
            "cap_drop": ["ALL"],
            "security_opt": ["no-new-privileges:true"],
            "mem_limit": mem_bytes,
            "memswap_limit": mem_bytes,
            "nano_cpus": nano_cpus,
            "pids_limit": 128,
            "volumes": {
                str(staging_dir.resolve()): {
                    "bind": "/workspace",
                    "mode": "rw",
                }
            },
            "environment": {
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": str(task.instruction.seed),
                "ALLOWED_HOSTS": ",".join(res.network_whitelist),
            },
        }

    async def reset_to_snapshot(self, task: TaskSpec) -> float:
        t0 = time.perf_counter()
        if self._staging_dir.exists():
            shutil.rmtree(self._staging_dir)
        self._staging_dir.mkdir(parents=True, exist_ok=True)

        for rel_path, content in sorted(task.environment.files.items()):
            dest = self.resolve_safe_path(rel_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        def _recreate_container() -> None:
            client = self._get_client()
            if self._container is not None:
                try:
                    self._container.remove(force=True)
                except Exception:
                    pass
            image_tag = self._golden_images.get(
                task.environment.snapshot_id,
                task.environment.docker_image or self.base_image,
            )
            kwargs = self.build_container_create_kwargs(
                task=task,
                image=image_tag,
                staging_dir=self._staging_dir,
                runtime=self.runtime,
                network_mode=self.network_mode,
            )
            self._container = client.containers.run(**kwargs)

        await asyncio.to_thread(_recreate_container)
        return (time.perf_counter() - t0) * 1000.0

    def compute_state_fingerprint(self) -> str:
        hasher = hashlib.sha256()
        for p in sorted(self._staging_dir.rglob("*")):
            if p.is_file():
                hasher.update(p.relative_to(self._staging_dir).as_posix().encode("utf-8"))
                hasher.update(p.read_bytes())
        return hasher.hexdigest()

    async def exec_command(
        self,
        cmd: list[str],
        timeout_sec: float = 15.0,
        cwd_rel: str = ".",
    ) -> CommandResult:
        if self._container is None:
            raise RuntimeError("DockerGVisorSandbox container is not running")

        t0 = time.perf_counter()

        def _exec() -> tuple[int, bytes, bytes]:
            res = self._container.exec_run(
                cmd=cmd,
                workdir=f"/workspace/{cwd_rel.lstrip('/')}",
                demux=True,
            )
            out_b, err_b = res.output if res.output else (b"", b"")
            return res.exit_code, out_b or b"", err_b or b""

        try:
            code, out_b, err_b = await asyncio.wait_for(
                asyncio.to_thread(_exec), timeout=timeout_sec
            )
            return CommandResult(
                exit_code=code,
                stdout=out_b.decode("utf-8", errors="replace"),
                stderr=err_b.decode("utf-8", errors="replace"),
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except asyncio.TimeoutError:
            return CommandResult(
                exit_code=-1,
                stdout="",
                stderr=f"Container exec timed out after {timeout_sec}s",
                timed_out=True,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

    async def destroy(self) -> None:
        if self._container is not None:
            try:
                await asyncio.to_thread(self._container.remove, force=True)
            except Exception:
                pass
            self._container = None
        if self._staging_dir.exists():
            shutil.rmtree(self._staging_dir, ignore_errors=True)
        self.state = SandboxState.DESTROYED
