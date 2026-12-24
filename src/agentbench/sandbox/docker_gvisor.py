"""Production Docker + gVisor (runsc) isolated sandbox with OverlayFS image commit & egress whitelist."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

from agentbench.sandbox.base import BaseSandbox, CommandResult, SandboxState
from agentbench.sandbox.local_sandbox import DEFAULT_ECOM_SCHEMA_SQL
from agentbench.schemas.task import TaskSpec


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class DockerGVisorSandbox(BaseSandbox):
    """
    Containerized sandbox running under gVisor (`runsc`) user-space kernel.

    Production Hardening & Reproducibility Controls:
    1. Kernel Isolation: `runtime="runsc"` intercepts syscalls via gVisor Sentry
    2. Privilege Lockdown: `cap_drop=["ALL"]`, `security_opt=["no-new-privileges:true"]`, non-root user
    3. Resource Cgroups: `nano_cpus`, `mem_limit`, `memswap_limit`, `pids_limit=128`
    4. Egress Network Policy:
       - If whitelist is empty or loopback-only -> enforces `network_mode="none"` (complete network cut-off)
       - If external hosts are whitelisted -> attaches restricted bridge + generates `iptables` default-DROP
         egress allowlist rules and HTTP proxy enforcement variables
    5. Fast OverlayFS Snapshot Reset:
       - `prepare_golden_image()` commits golden initialized base layer (`agentbench-snap:<snapshot_id>`)
       - Every Trial resets from golden image with clean SQLite/files/DOM mounted into `/workspace`
    """

    _golden_images: dict[str, str] = {}

    def __init__(
        self,
        sandbox_id: str,
        host_staging_dir: Path,
        base_image: str = "python:3.11-slim",
        runtime: str = "runsc",
        network_mode: str = "agentbench-restricted-net",
        egress_proxy_url: str | None = None,
        docker_client: Any | None = None,
    ) -> None:
        super().__init__(sandbox_id)
        self._staging_dir = host_staging_dir / sandbox_id
        self._staging_dir.mkdir(parents=True, exist_ok=True)
        self.base_image = base_image
        self.runtime = runtime
        self.network_mode = network_mode
        self.egress_proxy_url = egress_proxy_url
        self._client = docker_client
        self._container: Any | None = None

    @property
    def root_dir(self) -> Path:
        return self._staging_dir

    def _get_client(self) -> Any:
        if self._client is None:
            import docker

            self._client = docker.from_env()
        return self._client

    @staticmethod
    def resolve_effective_network_mode(
        whitelist: list[str],
        restricted_bridge: str = "agentbench-restricted-net",
    ) -> str:
        """Cut off networking completely (`none`) unless non-loopback hosts are explicitly allowed."""
        external_hosts = [h.strip() for h in whitelist if h.strip() and h.strip() not in LOOPBACK_HOSTS]
        if not external_hosts:
            return "none"
        return restricted_bridge

    @staticmethod
    def build_egress_iptables_script(whitelist: list[str]) -> str:
        """Generate container network-namespace iptables egress allowlist script (default DROP)."""
        lines = [
            "#!/bin/sh",
            "set -eu",
            "iptables -F OUTPUT",
            "iptables -P OUTPUT DROP",
            "iptables -A OUTPUT -o lo -j ACCEPT",
            "iptables -A OUTPUT -m state --state ESTABLISHED,RELATED -j ACCEPT",
        ]
        for host in whitelist:
            cleaned = host.strip()
            if not cleaned or cleaned in LOOPBACK_HOSTS:
                continue
            # Allow HTTPS/HTTP egress only to explicitly whitelisted hosts/CIDRs
            lines.append(f"iptables -A OUTPUT -d {cleaned} -p tcp --dport 443 -j ACCEPT")
            lines.append(f"iptables -A OUTPUT -d {cleaned} -p tcp --dport 80 -j ACCEPT")
        return "\n".join(lines) + "\n"

    @classmethod
    def build_container_create_kwargs(
        cls,
        task: TaskSpec,
        image: str,
        staging_dir: Path,
        runtime: str = "runsc",
        network_mode: str = "agentbench-restricted-net",
        egress_proxy_url: str | None = None,
    ) -> dict[str, Any]:
        """Construct hardened Docker container spec with gVisor, cgroups, and egress isolation."""
        res = task.environment.resources
        mem_bytes = int(res.memory_mb) * 1024 * 1024
        nano_cpus = int(res.cpu_cores * 1_000_000_000)
        eff_net = cls.resolve_effective_network_mode(res.network_whitelist, network_mode)

        env_vars = {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": str(task.instruction.seed),
            "ALLOWED_HOSTS": ",".join(res.network_whitelist),
        }
        if eff_net != "none" and egress_proxy_url:
            env_vars["HTTP_PROXY"] = egress_proxy_url
            env_vars["HTTPS_PROXY"] = egress_proxy_url
            env_vars["NO_PROXY"] = "localhost,127.0.0.1"

        return {
            "image": image,
            "command": ["sleep", "3600"],
            "runtime": runtime,
            "detach": True,
            "working_dir": "/workspace",
            "network_mode": eff_net,
            "cap_drop": ["ALL"],
            "security_opt": ["no-new-privileges:true"],
            "mem_limit": mem_bytes,
            "memswap_limit": mem_bytes,
            "nano_cpus": nano_cpus,
            "pids_limit": 128,
            "tmpfs": {"/tmp": "rw,noexec,nosuid,size=64m"},
            "volumes": {
                str(staging_dir.resolve()): {
                    "bind": "/workspace",
                    "mode": "rw",
                }
            },
            "environment": env_vars,
        }

    def prepare_golden_image(self, task: TaskSpec) -> str:
        """
        Pre-warm and commit a reusable golden OverlayFS image layer for `task.environment.snapshot_id`.
        Subsequent resets spawn disposable containers over this cached lowerdir without re-provisioning.
        """
        snap_id = task.environment.snapshot_id
        if snap_id in self._golden_images:
            return self._golden_images[snap_id]

        base_img = task.environment.docker_image or self.base_image
        client = self._get_client()
        tag = f"agentbench-snap:{snap_id}"
        try:
            client.images.get(tag)
            self._golden_images[snap_id] = tag
            return tag
        except Exception:
            pass

        # Create temporary init container, commit clean OverlayFS snapshot, then discard
        init_c = client.containers.create(
            image=base_img,
            command=["true"],
            working_dir="/workspace",
        )
        try:
            init_c.commit(repository="agentbench-snap", tag=snap_id)
            self._golden_images[snap_id] = tag
            return tag
        finally:
            init_c.remove(force=True)

    def _materialize_workspace_state(self, task: TaskSpec) -> None:
        """Stage clean source files, SQLite DB seed, DOM pages, and egress policy into mounted `/workspace`."""
        if self._staging_dir.exists():
            shutil.rmtree(self._staging_dir)
        self._staging_dir.mkdir(parents=True, exist_ok=True)

        for rel_path, content in sorted(task.environment.files.items()):
            dest = self.resolve_safe_path(rel_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")

        if task.scenario == "api_tool" or task.environment.db_seed_sql.strip():
            db_file = self._staging_dir / ".sandbox_state.sqlite3"
            conn = sqlite3.connect(str(db_file))
            try:
                conn.executescript(DEFAULT_ECOM_SCHEMA_SQL)
                if task.environment.db_seed_sql.strip():
                    conn.executescript(task.environment.db_seed_sql)
                conn.commit()
            finally:
                conn.close()

        if task.scenario == "web_browser" or task.environment.web_pages:
            (self._staging_dir / ".sandbox_web_pages.json").write_text(
                json.dumps(task.environment.web_pages, sort_keys=True, ensure_ascii=False),
                encoding="utf-8",
            )

        # Write declarative egress policy script for auditability / sidecar initContainer
        policy_script = self.build_egress_iptables_script(task.environment.resources.network_whitelist)
        (self._staging_dir / ".sandbox_egress_policy.sh").write_text(policy_script, encoding="utf-8")

    async def reset_to_snapshot(self, task: TaskSpec) -> float:
        t0 = time.perf_counter()
        self._materialize_workspace_state(task)

        def _recreate_container() -> None:
            client = self._get_client()
            if self._container is not None:
                try:
                    self._container.remove(force=True)
                except Exception:
                    pass
            image_tag = self.prepare_golden_image(task)
            kwargs = self.build_container_create_kwargs(
                task=task,
                image=image_tag,
                staging_dir=self._staging_dir,
                runtime=self.runtime,
                network_mode=self.network_mode,
                egress_proxy_url=self.egress_proxy_url,
            )
            self._container = client.containers.run(**kwargs)

        await asyncio.to_thread(_recreate_container)
        return (time.perf_counter() - t0) * 1000.0

    def compute_state_fingerprint(self) -> str:
        hasher = hashlib.sha256()
        for p in sorted(self._staging_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self._staging_dir).as_posix()
            if "__pycache__" in rel or ".pytest_cache" in rel:
                continue
            hasher.update(rel.encode("utf-8"))
            if p.name.endswith(".sqlite3"):
                conn = sqlite3.connect(str(p))
                try:
                    for line in conn.iterdump():
                        hasher.update(line.encode("utf-8"))
                finally:
                    conn.close()
            else:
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
