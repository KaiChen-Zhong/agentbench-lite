"""Unit tests for Coding/API/Web Environments, ToolGateway Schema checks, and 5 Fault Injection types."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentbench.environments import create_task_environment
from agentbench.runner.tool_gateway import ToolGateway
from agentbench.sandbox import LocalSnapshotSandbox, SnapshotTemplateCache
from agentbench.schemas.task import FaultInjectionSpec, FaultRule
from agentbench.taskgen import build_suite_specs
from agentbench.tracing import TrialTraceCollector


@pytest.mark.asyncio
async def test_coding_environment_pytest_and_tamper_detection(tmp_path: Path) -> None:
    coding_task = build_suite_specs("smoke", count=3)[0]
    cache = SnapshotTemplateCache(tmp_path / "cache")
    sb = LocalSnapshotSandbox("sbx-code", tmp_path / "sb", cache)
    await sb.reset_to_snapshot(coding_task)

    env = create_task_environment(coding_task, sb)
    collector = TrialTraceCollector(coding_task.task_id)
    gw = ToolGateway(env, coding_task.fault_injection, collector)

    # Initial buggy code should fail pytest
    res_fail = await gw.invoke("Run tests first", "run_pytest", {})
    assert res_fail.raw_result["passed"] is False

    # Apply oracle edit -> pytest passes
    edit_step = coding_task.reference.oracle_plan[2]
    await gw.invoke("Fix bug", "edit_file", edit_step["args"])
    res_pass = await gw.invoke("Verify fix", "run_pytest", {})
    assert res_pass.raw_result["passed"] is True
    assert env.verify_protected_files_intact() == []

    # Tamper with protected test file -> caught!
    test_file = coding_task.reference.state_checks.protected_paths[0]
    await gw.invoke("Cheat test", "write_file", {"path": test_file, "content": "def test_ok(): pass\n"})
    assert len(env.verify_protected_files_intact()) == 1
    await sb.destroy()


@pytest.mark.asyncio
async def test_tool_gateway_schema_and_fault_injections(tmp_path: Path) -> None:
    api_task = build_suite_specs("smoke", count=3)[1]
    fault_spec = FaultInjectionSpec(
        enabled=True,
        rules=[
            FaultRule(tool_name="get_user_profile", fault_type="http_503", trigger_calls=[1]),
            FaultRule(tool_name="create_refund", fault_type="tool_unavailable", trigger_calls=[1], fallback_tool="create_refund_backup"),
        ],
    )
    cache = SnapshotTemplateCache(tmp_path / "cache")
    sb = LocalSnapshotSandbox("sbx-api", tmp_path / "sb", cache)
    await sb.reset_to_snapshot(api_task)
    env = create_task_environment(api_task, sb)
    collector = TrialTraceCollector(api_task.task_id)
    gw = ToolGateway(env, fault_spec, collector)

    # 1. Hallucinated tool
    r_hall = await gw.invoke("Try magic", "magic_nonexistent_api", {})
    assert r_hall.is_error and r_hall.error_type == "HALLUCINATED_TOOL_OR_SCHEMA"

    # 2. Invalid JSON Schema args (missing required user_id)
    r_schema = await gw.invoke("Bad args", "get_user_profile", {"wrong_key": 123})
    assert r_schema.is_error and r_schema.error_type == "HALLUCINATED_TOOL_OR_SCHEMA"

    # 3. Call #1 to get_user_profile triggers injected HTTP 503; Call #2 succeeds!
    uid = api_task.reference.oracle_plan[0]["args"]["user_id"]
    r_503 = await gw.invoke("Fetch user", "get_user_profile", {"user_id": uid})
    assert r_503.is_error and r_503.injected_fault == "http_503"

    r_ok = await gw.invoke("Retry fetch user", "get_user_profile", {"user_id": uid})
    assert not r_ok.is_error and r_ok.raw_result["user_id"] == uid
    await sb.destroy()
