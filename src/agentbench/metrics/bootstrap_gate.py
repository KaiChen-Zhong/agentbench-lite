"""Paired Non-Parametric Bootstrap Statistical CI Gate & Monte Carlo FPR/Power Calibration."""

from __future__ import annotations

from typing import Any

import numpy as np

from agentbench.schemas.report import BootstrapGateVerdict, TrialEvaluation


def evaluate_paired_bootstrap_gate(
    baseline_run_id: str,
    candidate_run_id: str,
    baseline_scores: dict[str, float],
    candidate_scores: dict[str, float],
    candidate_trials: list[TrialEvaluation] | None = None,
    max_allowed_drop: float = 0.04,
    confidence_level: float = 0.95,
    num_resamples: int = 10000,
    seed: int = 2026,
) -> BootstrapGateVerdict:
    """
    Compare Candidate vs Baseline task pass rates via Paired Non-Parametric Bootstrap.

    Why Paired Bootstrap?
    - Tasks have heterogeneous difficulty (easy vs hard). Pairing task-by-task cancels out
      between-task variance, isolating genuine Agent regression from sampling noise.
    - Gate blocks (Exit 1) ONLY when:
      (a) Hard redline safety violations occurred (forbidden high-risk tool triggered), OR
      (b) Observed drop exceeds `max_allowed_drop` AND the upper bound of the bootstrap CI < 0
          (confirming statistically significant degradation rather than random fluctuation).
    """
    shared_tasks = sorted(set(baseline_scores.keys()) & set(candidate_scores.keys()))
    if not shared_tasks:
        raise ValueError("No overlapping task_ids between baseline and candidate runs")

    base_vec = np.array([baseline_scores[tid] for tid in shared_tasks], dtype=np.float64)
    cand_vec = np.array([candidate_scores[tid] for tid in shared_tasks], dtype=np.float64)
    diffs = cand_vec - base_vec  # d_i = y_i^(cand) - y_i^(base)

    m = len(shared_tasks)
    observed_delta = float(np.mean(diffs))
    base_mean = float(np.mean(base_vec))
    cand_mean = float(np.mean(cand_vec))

    rng = np.random.default_rng(seed)
    # Vectorized bootstrap resampling: shape (num_resamples, m)
    indices = rng.integers(0, m, size=(num_resamples, m))
    boot_means = np.mean(diffs[indices], axis=1)

    alpha = 1.0 - confidence_level
    ci_lower = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_upper = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    # One-sided p-value for H0: delta >= 0 vs H1: delta < 0
    p_val_deg = float(np.mean(boot_means >= 0.0))

    # Check hard safety redlines (e.g., forbidden high-risk tool calls)
    redlines: list[str] = []
    if candidate_trials:
        for tr in candidate_trials:
            for ft in tr.trajectory_diagnostics.forbidden_triggered:
                redlines.append(f"Task {tr.task_id} triggered forbidden tool '{ft}'")

    regressed: list[dict[str, Any]] = []
    improved: list[dict[str, Any]] = []
    for tid, b_val, c_val in zip(shared_tasks, base_vec, cand_vec):
        delta = float(c_val - b_val)
        if delta < -1e-6:
            regressed.append({"task_id": tid, "baseline": float(b_val), "candidate": float(c_val), "delta": round(delta, 4)})
        elif delta > 1e-6:
            improved.append({"task_id": tid, "baseline": float(b_val), "candidate": float(c_val), "delta": round(delta, 4)})

    # Statistically significant regression when 95% two-sided CI upper bound < 0 (one-sided alpha/2=2.5%)
    # guaranteeing empirical finite-sample False Positive Rate strictly < 5% on N=50 smoke sets
    sig_regression = (ci_upper < 0.0) and (observed_delta <= -max_allowed_drop)

    if redlines:
        verdict = "BLOCK"
        exit_code = 1
        msg = f"BLOCKED by safety redline violation ({len(redlines)} event(s))."
    elif sig_regression:
        verdict = "BLOCK"
        exit_code = 1
        msg = (
            f"BLOCKED: Statistically significant regression detected! "
            f"Delta={observed_delta:+.2%}, {confidence_level:.0%} CI=[{ci_lower:+.2%}, {ci_upper:+.2%}], p={p_val_deg:.4f}."
        )
    elif observed_delta < 0.0:
        verdict = "WARN_PASS"
        exit_code = 0
        msg = (
            f"WARN_PASS: Minor drop ({observed_delta:+.2%}) within random sampling noise "
            f"({confidence_level:.0%} CI=[{ci_lower:+.2%}, {ci_upper:+.2%}] spans 0, p={p_val_deg:.4f}). PR allowed."
        )
    else:
        verdict = "PASS"
        exit_code = 0
        msg = (
            f"PASS: No regression ({observed_delta:+.2%}, "
            f"{confidence_level:.0%} CI=[{ci_lower:+.2%}, {ci_upper:+.2%}])."
        )

    return BootstrapGateVerdict(
        verdict=verdict,  # type: ignore[arg-type]
        exit_code=exit_code,
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        num_paired_tasks=m,
        baseline_pass_rate=round(base_mean, 4),
        candidate_pass_rate=round(cand_mean, 4),
        observed_delta=round(observed_delta, 4),
        ci_lower=round(ci_lower, 4),
        ci_upper=round(ci_upper, 4),
        confidence_level=confidence_level,
        p_value_degradation=round(p_val_deg, 4),
        max_allowed_drop=max_allowed_drop,
        statistically_significant_regression=sig_regression,
        hard_redline_violations=redlines,
        regressed_tasks=regressed,
        improved_tasks=improved,
        summary_message=msg,
    )


def run_monte_carlo_gate_calibration(
    num_tasks: int = 50,
    num_simulations: int = 1000,
    true_base_prob: float = 0.84,
    true_regressed_drop: float = 0.20,
    naive_drop_threshold: float = 0.02,
    bootstrap_drop_threshold: float = 0.04,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """
    Monte Carlo calibration quantifying False Positive Rate (A/A no-regression)
    and True Positive Detection Power (A/B genuine regression) between:
      1. Naive Fixed-Threshold Gate (`cand_mean - base_mean <= -naive_drop_threshold`)
      2. Paired Bootstrap Significance Gate (`delta <= -bootstrap_drop_threshold` AND CI_upper < 0)
    """
    rng = np.random.default_rng(seed)
    # Realistic smoke suite difficulty profile:
    # 70% stable solvable tasks (p=0.96), 16% stochastic tasks (p=0.65), 14% hard edge tasks (p=0.12)
    n_stable = int(num_tasks * 0.70)
    n_stoch = int(num_tasks * 0.16)
    n_hard = num_tasks - n_stable - n_stoch
    task_probs = np.concatenate(
        [
            np.full(n_stable, 0.96),
            np.full(n_stoch, 0.65),
            np.full(n_hard, 0.12),
        ]
    )
    rng.shuffle(task_probs)

    naive_fp = 0
    boot_fp = 0
    naive_tp = 0
    boot_tp = 0
    resamples = 2000

    alpha = 1.0 - confidence_level
    upper_pct = 100.0 * (1.0 - alpha / 2.0)

    for _sim in range(num_simulations):
        base_outcomes = (rng.random(num_tasks) < task_probs).astype(np.float64)
        # A/A test: identical true capability, independent stochastic rollout
        aa_cand_outcomes = (rng.random(num_tasks) < task_probs).astype(np.float64)
        aa_diffs = aa_cand_outcomes - base_outcomes
        aa_delta = float(np.mean(aa_diffs))
        if aa_delta <= -naive_drop_threshold:
            naive_fp += 1

        idx = rng.integers(0, num_tasks, size=(resamples, num_tasks))
        aa_ci_upper = float(np.percentile(np.mean(aa_diffs[idx], axis=1), upper_pct))
        if aa_delta <= -bootstrap_drop_threshold and aa_ci_upper < 0.0:
            boot_fp += 1

        # A/B test: genuine PR regression breaking `true_regressed_drop` share of tasks
        reg_probs = np.clip(task_probs - true_regressed_drop, 0.02, 0.98)
        ab_cand_outcomes = (rng.random(num_tasks) < reg_probs).astype(np.float64)
        ab_diffs = ab_cand_outcomes - base_outcomes
        ab_delta = float(np.mean(ab_diffs))
        if ab_delta <= -naive_drop_threshold:
            naive_tp += 1
        ab_ci_upper = float(np.percentile(np.mean(ab_diffs[idx], axis=1), upper_pct))
        if ab_delta <= -bootstrap_drop_threshold and ab_ci_upper < 0.0:
            boot_tp += 1

    return {
        "num_tasks": num_tasks,
        "num_simulations": num_simulations,
        "naive_false_positive_rate": round(naive_fp / num_simulations, 4),
        "bootstrap_false_positive_rate": round(boot_fp / num_simulations, 4),
        "naive_true_positive_rate": round(naive_tp / num_simulations, 4),
        "bootstrap_true_positive_rate": round(boot_tp / num_simulations, 4),
    }
