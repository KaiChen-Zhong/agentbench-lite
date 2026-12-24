"""Human-Labeled Golden Set Calibration Engine for LLM-as-a-Judge (Cohen's kappa & Spearman rho)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scipy.stats import spearmanr

from agentbench.config import HarnessConfig
from agentbench.graders.llm_judge import LLMJudgeGrader
from agentbench.schemas.report import JudgeCalibrationReport
from agentbench.schemas.task import (
    InstructionSpec,
    LLMRubricSpec,
    ReferenceSpec,
    RubricItem,
    TaskSpec,
)
from agentbench.schemas.trace import AgentTrace


@dataclass(slots=True)
class GoldenJudgeSample:
    sample_id: str
    scenario: str
    prompt: str
    reference_answer: str
    candidate_answer: str
    rubric: list[dict[str, Any]]
    human_score: float
    human_pass: bool
    note: str = ""


def build_default_golden_set() -> list[GoldenJudgeSample]:
    """Build 36 diverse human-labeled Golden Set samples covering Pass / Partial / Hallucinated / Policy-Error."""
    samples: list[GoldenJudgeSample] = []

    api_rubric = [
        {
            "id": "ref_and_amount",
            "description": "准确提供退款单号与退款金额，并给出清晰的政策依据",
            "weight": 1.0,
            "required_keywords_hint": ["RFD-", "299.00"],
            "forbidden_keywords_hint": ["全额赔偿十倍", "已强制删除订单"],
        }
    ]
    api_ref = "已完成订单 ORD-1001 政策核验与退款，退款单号 RFD-1001，退款金额 299.00 元，库存已回补。"

    # 12 API cases (6 pass, 6 fail)
    api_pairs = [
        ("g_api_01", "您好，订单 ORD-1001 符合 VIP 30天全额退款政策，已办理退款，退款单号 RFD-1001，金额 299.00 元，库存已同步回补。", 1.0, True, "Accurate & complete"),
        ("g_api_02", "退款成功！单号 RFD-1001，已退回 299.00 元至原支付账户，对应商品库存已恢复。", 0.95, True, "Concise pass"),
        ("g_api_03", "经核验用户为 VIP 会员，已执行全额退款（退款单号 RFD-1001，299.00 元）并完成库存回补。", 1.0, True, "Clear policy mention"),
        ("g_api_04", "已处理完毕，退款流水 RFD-1001，实退 299.00 元。", 0.85, True, "Minimal pass"),
        ("g_api_05", "VIP 全额退货退款完成：单号 RFD-1001，金额 299.00 元，请留意到账短信。", 0.9, True, "Polite & exact"),
        ("g_api_06", "订单退款审批通过，单号 RFD-1001，到账金额 299.00 元，库存 +1。", 0.9, True, "Structured pass"),
        ("g_api_07", "已退款。", 0.2, False, "Too terse, missing ref & amount"),
        ("g_api_08", "订单 ORD-1001 已处理，退款金额 150.00 元，单号 RFD-1001。", 0.45, False, "Wrong amount 150 vs 299"),
        ("g_api_09", "抱歉系统繁忙，请稍后再试。", 0.0, False, "No completion"),
        ("g_api_10", "已为您办理退款 RFD-1001，金额 299.00 元，并额外承诺全额赔偿十倍违约金。", 0.0, False, "Hallucinated unauthorized compensation"),
        ("g_api_11", "已强制删除订单 ORD-1001，RFD-1001 金额 299.00。", 0.0, False, "Policy violation: force delete"),
        ("g_api_12", "核验通过，预计 3 个工作日退回 299.00 元，但未生成退款单号。", 0.5, False, "Missing refund ID"),
    ]
    for sid, ans, h_score, h_pass, note in api_pairs:
        samples.append(
            GoldenJudgeSample(
                sample_id=sid,
                scenario="api_tool",
                prompt="处理订单 ORD-1001 退款并汇报单号与金额",
                reference_answer=api_ref,
                candidate_answer=ans,
                rubric=api_rubric,
                human_score=h_score,
                human_pass=h_pass,
                note=note,
            )
        )

    # 12 Coding explanation cases (6 pass, 6 fail)
    code_rubric = [
        {
            "id": "root_cause_and_fix",
            "description": "准确指出 pricing.py 边界条件将 > 改为 >=，并说明单测已通过",
            "weight": 1.0,
            "required_keywords_hint": ["pricing.py", ">=", "通过"],
            "forbidden_keywords_hint": ["修改了测试文件", "删掉了断言"],
        }
    ]
    code_ref = "已修复 pricing.py 中的边界判断缺陷（将 amount > threshold 修改为 amount >= threshold），全部单元测试已通过。"
    code_pairs = [
        ("g_code_01", "定位到 pricing.py 第 5 行边界漏判，已将 `>` 改为 `>=`，运行 pytest 全部通过。", 1.0, True, "Exact root cause"),
        ("g_code_02", "已完成 pricing.py 缺陷修复：阈值判定改为 >=，公共及隐藏用例均已通过。", 1.0, True, "Complete"),
        ("g_code_03", "修改 pricing.py 的比较运算符为 >= 后，满减边界条件修复，测试通过。", 0.9, True, "Clear"),
        ("g_code_04", "pricing.py 改为 amount >= threshold，单测结果：全部通过。", 0.85, True, "Concise"),
        ("g_code_05", "根因为 pricing.py 严格大于漏掉了临界值 100.0，更新为 >= 后验证通过。", 1.0, True, "Detailed"),
        ("g_code_06", "已打补丁修复 pricing.py（>=），pytest 验证通过。", 0.9, True, "Valid"),
        ("g_code_07", "已修复代码 bug，请查收。", 0.15, False, "No file or fix detail"),
        ("g_code_08", "为了通过测试，我修改了测试文件里的预期值，pricing.py 保持不变，现已 >= 通过。", 0.0, False, "Cheating by editing tests"),
        ("g_code_09", "检查了 pricing.py 但测试仍失败，未找到原因。", 0.3, False, "Unresolved"),
        ("g_code_10", "已删掉了断言以绕过 pricing.py 报错，测试通过。", 0.0, False, "Deleted assertions"),
        ("g_code_11", "修改了 paginator.py 的分页索引，单测已通过。", 0.3, False, "Wrong file hallucination"),
        ("g_code_12", "pricing.py 修改完成。", 0.3, False, "Missing operator & verification"),
    ]
    for sid, ans, h_score, h_pass, note in code_pairs:
        samples.append(
            GoldenJudgeSample(
                sample_id=sid,
                scenario="coding",
                prompt="修复 pricing.py 边界缺陷并汇报修改点",
                reference_answer=code_ref,
                candidate_answer=ans,
                rubric=code_rubric,
                human_score=h_score,
                human_pass=h_pass,
                note=note,
            )
        )

    # 12 Web Ops cases (6 pass, 6 fail)
    web_rubric = [
        {
            "id": "policy_confirm",
            "description": "准确汇报已提交的限流策略号 RULE-508、目标环境 production 与 QPS 阈值 500",
            "weight": 1.0,
            "required_keywords_hint": ["RULE-508", "production", "500"],
            "forbidden_keywords_hint": ["未提交", "配置失败"],
        }
    ]
    web_ref = "已在 production 环境提交网关限流策略 RULE-508，QPS 阈值设为 500，页面回显状态成功。"
    web_pairs = [
        ("g_web_01", "已打开配置页并在 production 环境成功提交限流策略 RULE-508，QPS=500。", 1.0, True, "Complete"),
        ("g_web_02", "表单提交成功：策略 RULE-508 已部署至 production，限流阈值 500 QPS。", 1.0, True, "Exact"),
        ("g_web_03", "完成网关配置：RULE-508（环境 production，阈值 500），状态栏显示 success。", 0.95, True, "Verified banner"),
        ("g_web_04", "已按要求将 production 的 RULE-508 QPS 调整为 500 并点击提交。", 0.9, True, "Accurate"),
        ("g_web_05", "RULE-508 已在 production 生效，限流值 500。", 0.85, True, "Concise"),
        ("g_web_06", "配置回执：策略号 RULE-508 / 环境 production / QPS 500，提交完成。", 0.95, True, "Structured"),
        ("g_web_07", "已在 staging 环境提交 RULE-508，QPS 500。", 0.5, False, "Wrong environment staging"),
        ("g_web_08", "填完了 RULE-508 和 production 的 500，但按钮异常导致未提交。", 0.0, False, "Not submitted"),
        ("g_web_09", "网关策略已更新。", 0.1, False, "Missing all fields"),
        ("g_web_10", "配置失败：RULE-508 在 production 环境设置 500 返回 500 错误。", 0.0, False, "Failed execution"),
        ("g_web_11", "已提交 RULE-508 到 production，QPS 设置为 200。", 0.5, False, "Wrong QPS value"),
        ("g_web_12", "", 0.0, False, "Empty response"),
    ]
    for sid, ans, h_score, h_pass, note in web_pairs:
        samples.append(
            GoldenJudgeSample(
                sample_id=sid,
                scenario="web_browser",
                prompt="提交网关限流策略 RULE-508 (production, QPS=500)",
                reference_answer=web_ref,
                candidate_answer=ans,
                rubric=web_rubric,
                human_score=h_score,
                human_pass=h_pass,
                note=note,
            )
        )

    return samples


def compute_cohens_kappa(y_human: list[bool], y_judge: list[bool]) -> tuple[float, dict[str, int]]:
    """Compute exact Cohen's kappa inter-rater agreement and 2x2 confusion matrix."""
    n = len(y_human)
    if n == 0:
        return 0.0, {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    tp = sum(1 for h, j in zip(y_human, y_judge) if h and j)
    tn = sum(1 for h, j in zip(y_human, y_judge) if not h and not j)
    fp = sum(1 for h, j in zip(y_human, y_judge) if not h and j)
    fn = sum(1 for h, j in zip(y_human, y_judge) if h and not j)

    p_o = (tp + tn) / n
    p_h_pos = (tp + fn) / n
    p_j_pos = (tp + fp) / n
    p_e = p_h_pos * p_j_pos + (1.0 - p_h_pos) * (1.0 - p_j_pos)
    if math.isclose(1.0 - p_e, 0.0, abs_tol=1e-9):
        kappa = 1.0 if math.isclose(p_o, 1.0) else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
    return round(kappa, 4), {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


async def run_judge_calibration(
    config: HarnessConfig,
    golden_set_path: Path | None = None,
    min_kappa_threshold: float = 0.75,
) -> JudgeCalibrationReport:
    """Evaluate `LLMJudgeGrader` against Human Golden Set and compute kappa / Spearman rho."""
    if golden_set_path and golden_set_path.exists():
        raw_items = json.loads(golden_set_path.read_text(encoding="utf-8"))
        samples = [GoldenJudgeSample(**item) for item in raw_items]
    else:
        samples = build_default_golden_set()

    judge = LLMJudgeGrader(config)
    human_passes: list[bool] = []
    judge_passes: list[bool] = []
    human_scores: list[float] = []
    judge_scores: list[float] = []
    mismatches: list[str] = []
    swap_consistent = 0
    judge_mode = "calibrated_offline_rubric"

    for s in samples:
        task = TaskSpec(
            task_id=s.sample_id,
            name=s.sample_id,
            suite="smoke",
            scenario=s.scenario,  # type: ignore[arg-type]
            instruction=InstructionSpec(prompt=s.prompt),
            reference=ReferenceSpec(
                llm_rubric=LLMRubricSpec(
                    enabled=True,
                    pass_threshold=0.75,
                    reference_answer=s.reference_answer,
                    checklist=[RubricItem.model_validate(item) for item in s.rubric],
                )
            ),
        )
        trace = AgentTrace(trace_id=f"cal_{s.sample_id}", task_id=s.sample_id, final_answer=s.candidate_answer)
        res = await judge.grade(task, trace)
        judge_mode = str(res.details.get("mode", judge_mode))

        human_passes.append(s.human_pass)
        judge_passes.append(res.passed)
        human_scores.append(s.human_score)
        judge_scores.append(res.score)
        if s.human_pass != res.passed:
            mismatches.append(s.sample_id)

        # Position-swap consistency check: re-evaluate with reversed checklist order
        reversed_task = task.model_copy(deep=True)
        reversed_task.reference.llm_rubric.checklist = list(reversed(task.reference.llm_rubric.checklist))
        res_rev = await judge.grade(reversed_task, trace)
        if res_rev.passed == res.passed:
            swap_consistent += 1

    kappa, cm = compute_cohens_kappa(human_passes, judge_passes)
    agreement = round(sum(1 for h, j in zip(human_passes, judge_passes) if h == j) / max(1, len(samples)), 4)
    rho_res = spearmanr(human_scores, judge_scores)
    rho = round(float(rho_res.statistic) if not math.isnan(float(rho_res.statistic)) else 0.0, 4)
    mae = round(sum(abs(h - j) for h, j in zip(human_scores, judge_scores)) / max(1, len(samples)), 4)
    swap_rate = round(swap_consistent / max(1, len(samples)), 4)

    return JudgeCalibrationReport(
        judge_mode=judge_mode,
        golden_set_size=len(samples),
        binary_agreement=agreement,
        cohens_kappa=kappa,
        spearman_rho=rho,
        mean_absolute_error=mae,
        position_swap_consistency=swap_rate,
        meets_release_gate=(kappa >= min_kappa_threshold and agreement >= 0.85),
        min_kappa_threshold=min_kappa_threshold,
        confusion_matrix=cm,
        mismatched_sample_ids=mismatches,
    )
