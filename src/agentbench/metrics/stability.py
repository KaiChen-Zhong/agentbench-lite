"""Exact Non-Determinism & Reliability Metrics: Unbiased pass@k and Production pass^k."""

from __future__ import annotations

import math


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """
    Unbiased estimator for pass@k (Chen et al., Codex / SWE-bench):
    Probability that at least 1 of k independent trials succeeds given c successes in n runs.
        pass@k = 1 - C(n - c, k) / C(n, k)
    """
    if n <= 0 or k <= 0:
        return 0.0
    if k > n:
        k = n
    if n - c < k:
        return 1.0
    return round(1.0 - (math.comb(n - c, k) / math.comb(n, k)), 4)


def compute_pass_hat_k(n: int, c: int, k: int) -> float:
    """
    Production reliability metric pass^k (Yao et al., tau-bench):
    Probability that ALL k consecutive independent invocations succeed.
        pass^k = (c / n) ^ k
    """
    if n <= 0 or k <= 0:
        return 0.0
    p = max(0.0, min(1.0, c / n))
    return round(p**k, 4)


def compute_stability_curve(n: int, c: int, ks: tuple[int, ...] = (1, 3, 5)) -> tuple[dict[int, float], dict[int, float]]:
    """Compute both pass@k and pass^k dictionaries for requested k values."""
    at_k: dict[int, float] = {}
    hat_k: dict[int, float] = {}
    for k in ks:
        if k <= n:
            at_k[k] = compute_pass_at_k(n, c, k)
        hat_k[k] = compute_pass_hat_k(n, c, k)
    return at_k, hat_k
