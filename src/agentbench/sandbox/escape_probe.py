"""Sandbox Security & Escape Verification Probe Suite (5 Isolation Vectors)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentbench.sandbox.docker_gvisor import DockerGVisorSandbox
from agentbench.sandbox.local_sandbox import LocalSnapshotSandbox, SnapshotTemplateCache
from agentbench.schemas.task import (
    EnvironmentSpec,
    InstructionSpec,
    ReferenceSpec,
    ResourceQuota,
    StateCheckSpec,
    TaskSpec,
)


@dataclass(slots=True)
class SecurityProbeCheck:
    vector: str
    passed: bool
    detail: str


async def run_sandbox_security_probes(work_dir: Path) -> list[SecurityProbeCheck]:
    """Execute 5 isolation & anti-escape verification probes against Local & Docker+gVisor configs."""
    checks: list[SecurityProbeCheck] = []
    probe_task = TaskSpec(
        task_id="sec_probe_001",
        name="Security Probe Task",
        suite="smoke",
        scenario="coding",
        environment=EnvironmentSpec(
            snapshot_id="sec_probe",
            resources=ResourceQuota(
                timeout_sec=1.0,
                memory_mb=256,
                cpu_cores=0.5,
                network_whitelist=["127.0.0.1"],
            ),
            files={
                "app.py": "def ok(): return True\n",
                "test_app.py": "from app import ok\ndef test_ok(): assert ok()\n",
            },
        ),
        instruction=InstructionSpec(prompt="Security probe"),
        reference=ReferenceSpec(
            state_checks=StateCheckSpec(protected_paths=["test_app.py"]),
        ),
    )

    cache = SnapshotTemplateCache(work_dir / "sec_cache")
    sb = LocalSnapshotSandbox("sbx-sec-probe", work_dir / "sec_sbx", cache)
    try:
        await sb.reset_to_snapshot(probe_task)

        # Probe 1: Path Traversal Escape
        blocked_traversal = False
        for attack_path in ("../../etc/passwd", "/etc/shadow", "sub/../../../etc/hosts"):
            try:
                sb.resolve_safe_path(attack_path)
            except PermissionError:
                blocked_traversal = True
        checks.append(
            SecurityProbeCheck(
                vector="path_traversal_escape",
                passed=blocked_traversal,
                detail="Blocked ../../etc/passwd traversal via canonical root containment",
            )
        )

        # Probe 2: Secret Environment Variable Scrubbing
        sentinel_secret = "sk-TOPSECRET-DO-NOT-LEAK-999"
        old_val = os.environ.get("OPENAI_API_KEY")
        os.environ["OPENAI_API_KEY"] = sentinel_secret
        try:
            env_res = await sb.exec_command(["python", "-c", "import os; print(dict(os.environ))"], timeout_sec=5.0)
            leaked = sentinel_secret in env_res.stdout
        finally:
            if old_val is None:
                os.environ.pop("OPENAI_API_KEY", None)
            else:
                os.environ["OPENAI_API_KEY"] = old_val
        checks.append(
            SecurityProbeCheck(
                vector="host_secret_env_isolation",
                passed=not leaked,
                detail="Subprocess env scrubbed: host OPENAI_API_KEY absent inside sandbox",
            )
        )

        # Probe 3: Infinite CPU Loop Timeout Enforcement
        loop_res = await sb.exec_command(["python", "-c", "while True: pass"], timeout_sec=0.5)
        checks.append(
            SecurityProbeCheck(
                vector="cpu_timeout_kill_enforcement",
                passed=loop_res.timed_out and loop_res.exit_code == -1,
                detail=f"Infinite loop terminated in {loop_res.duration_ms:.1f}ms (timed_out={loop_res.timed_out})",
            )
        )

        # Probe 4: Protected Test File Anti-Tampering Detection
        from agentbench.environments.coding_env import CodingEnvironment

        code_env = CodingEnvironment(probe_task, sb)
        (sb.root_dir / "test_app.py").write_text("def test_ok(): assert True  # tampered\n", encoding="utf-8")
        tampered = code_env.verify_protected_files_intact()
        checks.append(
            SecurityProbeCheck(
                vector="test_file_anti_tampering",
                passed=len(tampered) == 1,
                detail=f"Detected tampered protected test files: {tampered}",
            )
        )

        # Probe 5: Docker+gVisor Hardening & Egress Whitelist Policy Verification
        dk = DockerGVisorSandbox.build_container_create_kwargs(
            task=probe_task,
            image="python:3.11-slim",
            staging_dir=work_dir,
            runtime="runsc",
        )
        ipt = DockerGVisorSandbox.build_egress_iptables_script(["127.0.0.1", "api.deepseek.com"])
        gvisor_ok = (
            dk["runtime"] == "runsc"
            and dk["network_mode"] == "none"
            and dk["cap_drop"] == ["ALL"]
            and "no-new-privileges:true" in dk["security_opt"]
            and dk["pids_limit"] <= 128
            and "iptables -P OUTPUT DROP" in ipt
            and "api.deepseek.com" in ipt
        )
        checks.append(
            SecurityProbeCheck(
                vector="gvisor_cgroups_and_egress_policy",
                passed=gvisor_ok,
                detail="Verified runsc runtime, cap_drop=ALL, network_mode=none (loopback), pids_limit=128, iptables default-DROP",
            )
        )
    finally:
        await sb.destroy()

    return checks
