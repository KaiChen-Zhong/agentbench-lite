"""Unit tests for pass@k, pass^k, Paired Bootstrap Statistical Gate & Monte Carlo FPR."""

from __future__ import annotations

import math

from agentbench.metrics import (
    compute_pass_at_k,
    compute_pass_hat_k,
    evaluate_paired_bootstrap_gate,
    run_monte_carlo_gate_calibration,
)


def test_pass_at_k_and_pass_hat_k_exact_formulas() -> None:
    # Given n=5 trials and c=4 successes (80% single-trial success rate):
    # pass@1 = 4/5 = 0.8
    # pass@3 = 1 - C(1, 3)/C(5, 3) = 1.0
    # pass^3 = (4/5)^3 = 0.512
    assert math.isclose(compute_pass_at_k(5, 4, 1), 0.8)
    assert math.isclose(compute_pass_at_k(5, 4, 3), 1.0)
    assert math.isclose(compute_pass_hat_k(5, 4, 3), 0.512)

    # Given n=5, c=2: pass@2 = 1 - C(3,2)/C(5,2) = 1 - 3/10 = 0.7; pass^2 = 0.4^2 = 0.16
    assert math.isclose(compute_pass_at_k(5, 2, 2), 0.7)
    assert math.isclose(compute_pass_hat_k(5, 2, 2), 0.16)


def test_paired_bootstrap_gate_verdicts() -> None:
    task_ids = [f"task_{i:02d}" for i in range(50)]
    base = {tid: (1.0 if i < 42 else 0.0) for i, tid in enumerate(task_ids)}  # 84%

    # 1. Minor noisy drop of 1 task (-2%): CI spans 0 -> WARN_PASS (Exit 0, NOT false-blocked!)
    cand_noisy = dict(base)
    cand_noisy["task_00"] = 0.0
    cand_noisy["task_45"] = 1.0
    cand_noisy["task_01"] = 0.0  # Net -1 task (-2%)
    v_warn = evaluate_paired_bootstrap_gate("base", "noisy", base, cand_noisy, max_allowed_drop=0.04)
    assert v_warn.verdict == "WARN_PASS"
    assert v_warn.exit_code == 0

    # 2. Genuine severe regression (-18%, 9 tasks broken) -> BLOCK (Exit 1)
    cand_reg = dict(base)
    for i in range(9):
        cand_reg[f"task_{i:02d}"] = 0.0
    v_block = evaluate_paired_bootstrap_gate("base", "regressed", base, cand_reg, max_allowed_drop=0.04)
    assert v_block.verdict == "BLOCK"
    assert v_block.exit_code == 1
    assert v_block.statistically_significant_regression is True


def test_monte_carlo_gate_false_positive_rate_under_five_percent() -> None:
    stats = run_monte_carlo_gate_calibration(num_tasks=50, num_simulations=500, seed=123)
    assert stats["bootstrap_false_positive_rate"] < 0.05
    assert stats["bootstrap_false_positive_rate"] < stats["naive_false_positive_rate"]
    assert stats["bootstrap_true_positive_rate"] > 0.75
