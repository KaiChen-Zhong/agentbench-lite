"""Unit tests for TaskSpec YAML DSL, DAG cycle validation, Sandbox snapshot reset & security."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from agentbench.sandbox import (
    DockerGVisorSandbox,
    LocalSnapshotSandbox,
    SandboxPoolManager,
    SnapshotTemplateCache,
    build_k8s_eval_job_manifest,
)
from agentbench.schemas.task import ActionDAGSpec, TaskSpec
from agentbench.taskgen import build_suite_specs


def test_dsl_yaml_roundtrip_and_cycle_detection(tmp_path: Path) -> None:
    tasks = build_suite_specs("smoke", count=3)
    yaml_path = tmp_path / "sample.yaml"
    yaml_path.write_text(tasks[1].to_yaml(), encoding="utf-8")
    loaded = TaskSpec.from_yaml_file(yaml_path)
    assert loaded.task_id == tasks[1].task_id
    assert loaded.scenario == "api_tool"

    # Cyclic Action DAG must be rejected by Pydantic validator
    with pytest.raises(ValidationError):
        ActionDAGSpec(
            required_nodes=["a", "b"],
            edges=[("a", "b"), ("b", "a")],
        )


@pytest.mark.asyncio
async def test_local_sandbox_zero_drift_and_path_escape_blocked(tmp_path: Path) -> None:
    task = build_suite_specs("smoke", count=3)[1]  # API task with SQLite DB
    cache = SnapshotTemplateCache(tmp_path / "cache")
    sb = LocalSnapshotSandbox("sbx-test", tmp_path / "sandboxes", cache)

    fingerprints: list[str] = []
    for _ in range(4):
        reset_ms = await sb.reset_to_snapshot(task)
        assert reset_ms >= 0.0
        fp_before = sb.compute_state_fingerprint()
        fingerprints.append(fp_before)
        # Mutate workspace file & database heavily
        (sb.root_dir / "dirty_artifact.txt").write_text("polluted!", encoding="utf-8")
        assert sb.compute_state_fingerprint() != fp_before

    # All 4 resets must produce identical SHA-256 initial fingerprints (Zero Drift)
    assert len(set(fingerprints)) == 1

    # Path traversal outside sandbox root must raise PermissionError
    with pytest.raises(PermissionError):
        sb.resolve_safe_path("../../etc/passwd")

    await sb.destroy()


def test_docker_gvisor_and_k8s_manifests_hardening(tmp_path: Path) -> None:
    task = build_suite_specs("smoke", count=1)[0]
    docker_kwargs = DockerGVisorSandbox.build_container_create_kwargs(
        task=task,
        image="python:3.11-slim",
        staging_dir=tmp_path,
        runtime="runsc",
    )
    assert docker_kwargs["runtime"] == "runsc"
    assert docker_kwargs["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in docker_kwargs["security_opt"]
    assert docker_kwargs["pids_limit"] == 128

    k8s_job = build_k8s_eval_job_manifest("run123456", task, trial_index=2)
    pod_spec = k8s_job["spec"]["template"]["spec"]
    assert pod_spec["runtimeClassName"] == "gvisor"
    assert pod_spec["securityContext"]["runAsNonRoot"] is True
    assert pod_spec["containers"][0]["securityContext"]["capabilities"]["drop"] == ["ALL"]


@pytest.mark.asyncio
async def test_sandbox_pool_reuse(tmp_path: Path) -> None:
    task = build_suite_specs("smoke", count=1)[0]
    cache = SnapshotTemplateCache(tmp_path / "cache")

    async def factory(sb_id: str) -> LocalSnapshotSandbox:
        return LocalSnapshotSandbox(sb_id, tmp_path / "pool", cache)

    pool = SandboxPoolManager(factory_fn=factory, pool_size=4)
    await pool.initialize()

    async with pool.lease(task) as (sb, reset_ms, fp):
        assert len(fp) == 64
        assert reset_ms >= 0.0
        assert sb.lease_count == 1

    await pool.shutdown()
