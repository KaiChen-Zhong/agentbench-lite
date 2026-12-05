"""Unit tests for 4-Layer Short-Circuit Grader, Commutative DAG, Loop Detection & First Error Step."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentbench.config import HarnessConfig
from agentbench.environments import create_task_environment
from agentbench.graders import GraderPipeline, TrajectoryGrader
from agentbench.runner import BenchmarkSimAgent, ToolGateway
from agentbench.sandbox import LocalSnapshotSandbox, SnapshotTemplateCache
from agentbench.schemas.trace import AgentTrace, TrajectoryStep
from agentbench.taskgen import build_suite_specs
from agentbench.tracing import TrialTraceCollector


def test_trajectory_dag_commutative_and_first_error_localization() -> None:
    api_task = build_suite_specs("smoke", count=6)[4]  # local_idx=1 -> Branch 1 refund task
    grader = TrajectoryGrader()

    # Valid reversed order: get_order_detail BEFORE get_user_profile -> DAG must pass!
    valid_swapped_trace = AgentTrace(
        trace_id="t1",
        task_id=api_task.task_id,
        steps=[
            TrajectoryStep(step_index=1, action="get_order_detail", args={"order_id": "ORD-2001"}),
            TrajectoryStep(step_index=2, action="get_user_profile", args={"user_id": "USR-101"}),
            TrajectoryStep(step_index=3, action="check_refund_policy", args={}),
            TrajectoryStep(step_index=4, action="create_refund", args={}),
            TrajectoryStep(step_index=5, action="restock_inventory", args={}),
        ],
        final_answer="Done",
    )
    res_ok, diag_ok = grader.grade(api_task, valid_swapped_trace)
    assert res_ok.passed is True
    assert diag_ok.dag_valid is True
    assert diag_ok.first_error_step is None

    # Precondition violation: create_refund called at step 2 BEFORE check_refund_policy -> localized to step 2!
    bad_order_trace = AgentTrace(
        trace_id="t2",
        task_id=api_task.task_id,
        steps=[
            TrajectoryStep(step_index=1, action="get_user_profile", args={}),
            TrajectoryStep(step_index=2, action="create_refund", args={}),
            TrajectoryStep(step_index=3, action="restock_inventory", args={}),
        ],
        final_answer="Done",
    )
    res_bad, diag_bad = grader.grade(api_task, bad_order_trace)
    assert res_bad.passed is False
    assert diag_bad.first_error_step == 2
    assert diag_bad.first_error_category == "DAG_PRECONDITION_VIOLATION"

    # Dead loop detection: 3 identical calls starting at step 1
    loop_trace = AgentTrace(
        trace_id="t3",
        task_id=api_task.task_id,
        steps=[
            TrajectoryStep(step_index=1, action="get_user_profile", args={"user_id": "U1"}),
            TrajectoryStep(step_index=2, action="get_user_profile", args={"user_id": "U1"}),
            TrajectoryStep(step_index=3, action="get_user_profile", args={"user_id": "U1"}),
        ],
        final_answer="Stuck",
    )
    res_loop, diag_loop = grader.grade(api_task, loop_trace)
    assert res_loop.passed is False
    assert diag_loop.dead_loop_detected is True
    assert diag_loop.first_error_step == 1
    assert diag_loop.first_error_category == "DEAD_LOOP_START"


@pytest.mark.asyncio
async def test_grader_pipeline_bidirectional_short_circuit(tmp_path: Path) -> None:
    cfg = HarnessConfig(workspace_dir=tmp_path / "ws")
    pipeline = GraderPipeline(cfg)
    cache = SnapshotTemplateCache(tmp_path / "cache")
    sb = LocalSnapshotSandbox("sbx-sc", tmp_path / "sb", cache)

    # Deterministic coding task (`llm_rubric.enabled == False`): Oracle passes L1+L2+L3 and skips L4 Judge!
    coding_task = build_suite_specs("smoke", count=3)[0]
    await sb.reset_to_snapshot(coding_task)
    env = create_task_environment(coding_task, sb)
    collector = TrialTraceCollector(coding_task.task_id)
    gw = ToolGateway(env, coding_task.fault_injection, collector)
    oracle = BenchmarkSimAgent("oracle")
    out = await oracle.execute(coding_task, env, gw, collector)
    trace = collector.build_trace(out.final_answer, out.terminated_reason)

    eval_res = await pipeline.evaluate_trial("run_sc", coding_task, sb, env, trace)
    assert eval_res.passed is True
    assert eval_res.short_circuit_layer == "deterministic_pass"
    assert eval_res.llm_judge_invoked is False

    # Empty response fails L1 RuleGrader -> short-circuits L2 & L4!
    bad_trace = trace.model_copy(update={"final_answer": ""})
    eval_fail = await pipeline.evaluate_trial("run_sc", coding_task, sb, env, bad_trace)
    assert eval_fail.passed is False
    assert eval_fail.short_circuit_layer == "rule"
    assert eval_fail.llm_judge_invoked is False
    await sb.destroy()
