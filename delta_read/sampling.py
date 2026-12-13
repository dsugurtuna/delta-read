"""Numerical core of the V3 experiment. Full labels only enter retrospective replay."""

from typing import Any

import numpy as np


def partition_z_slabs(depth: int, slab_slices: int = 8) -> list[tuple[int, int]]:
    if depth <= 0 or slab_slices <= 0:
        raise ValueError("depth and slab_slices must be positive")
    slabs: list[tuple[int, int]] = []
    z = 0
    while z < depth:
        z_end = min(depth, z + slab_slices)
        if depth - z_end < slab_slices // 2 and z_end < depth:
            z_end = depth
        slabs.append((z, z_end))
        z = z_end
    return slabs


def compute_pps_inclusion_probs(
    weights: np.ndarray, budget_n: int, defensive_eps: float = 0.20
) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("weights must be a finite nonnegative vector")
    if not 0 < defensive_eps <= 1:
        raise ValueError("defensive_eps must be in (0, 1]")
    K, n = w.size, int(budget_n)
    if not (1 <= n <= K):
        raise ValueError(f"budget_n={n} out of range [1, {K}]")
    if n == K:
        return np.ones(K, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w_norm = (w / float(np.sum(w))) if float(np.sum(w)) > 1e-12 else np.full(K, 1.0 / K)
    p_mix = (1.0 - defensive_eps) * w_norm + defensive_eps * (1.0 / K)
    pi = np.zeros(K, dtype=np.float64)
    active = np.ones(K, dtype=bool)
    rem = float(n)
    for _ in range(K + 2):
        idx = np.flatnonzero(active)
        if idx.size == 0 or rem <= 1e-12:
            break
        s = float(np.sum(p_mix[idx]))
        prop = (
            (rem * (p_mix[idx] / s)) if s > 1e-12 else np.full(idx.size, rem / idx.size)
        )
        over = prop >= 1.0 - 1e-12
        if not np.any(over):
            pi[idx] = prop
            break
        pi[idx[over]] = 1.0
        active[idx[over]] = False
        rem -= float(np.sum(over))
    return np.clip(pi, 1e-12, 1.0)


def _systematic_pps_along(
    pi: np.ndarray, order: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Fixed-|S| systematic PPS along a caller-supplied index order with exact P(k in S)=pi_k."""
    K, n = pi.size, round(float(np.sum(pi)))
    cum = np.cumsum(pi[order])
    cum[-1] = float(n)
    targets = float(rng.random()) + np.arange(n, dtype=np.float64)
    pos = np.clip(np.searchsorted(cum, targets, side="right"), 0, K - 1)
    return np.sort(order[pos].astype(np.int64))


def _validate_pps_probs(pi: np.ndarray) -> tuple[np.ndarray, int, int]:
    pi = np.asarray(pi, dtype=np.float64)
    if pi.ndim != 1 or not np.isfinite(pi).all() or np.any(pi <= 0) or np.any(pi > 1):
        raise ValueError("invalid inclusion probabilities")
    K, n = pi.size, round(float(np.sum(pi)))
    if n < 1 or abs(pi.sum() - n) > 1e-8:
        raise ValueError("inclusion probabilities must sum to a positive integer")
    return pi, K, n


def systematic_randomized_pps(pi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exact Hartley-Rao / Goodman-Kish Systematic PPS: fixed |S|=n and exact P(k in S)=pi_k."""
    pi, K, n = _validate_pps_probs(pi)
    if n >= K:
        return np.arange(K, dtype=np.int64)
    return _systematic_pps_along(pi, rng.permutation(K), rng)


def systematic_ordered_pps(pi: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Systematic PPS in natural z-order (Cavalieri / stereology proportionator)."""
    pi, K, n = _validate_pps_probs(pi)
    if n >= K:
        return np.arange(K, dtype=np.int64)
    return _systematic_pps_along(pi, np.arange(K, dtype=np.int64), rng)


def _delta_read_weights(rec: dict[str, Any]) -> np.ndarray:
    K = rec["a"].size
    sym = (
        rec["sym"] / (float(np.mean(rec["sym"])) + 1e-8)
        if float(np.mean(rec["sym"])) > 1e-12
        else np.zeros(K)
    )
    ent = (
        rec["ent"] / (float(np.mean(rec["ent"])) + 1e-8)
        if float(np.mean(rec["ent"])) > 1e-12
        else np.zeros(K)
    )
    # Any patient-wide multiplier cancels when the budget is per patient.
    return sym + 0.5 * ent


def select_slabs(
    policy: str, rec: dict[str, Any], budget_n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    K = rec["a"].size
    n = max(1, min(K, int(budget_n)))
    if policy == "uniform":
        return np.sort(rng.choice(K, size=n, replace=False).astype(np.int64)), np.full(
            K, n / K, dtype=np.float64
        )
    if policy == "systematic_z":
        pi = np.full(K, n / K, dtype=np.float64)
        return systematic_ordered_pps(pi, rng), pi
    if policy == "disagreement_pps":
        pi = compute_pps_inclusion_probs(rec["sym"], n, 0.20)
        return systematic_randomized_pps(pi, rng), pi
    if policy == "disagreement_z":
        pi = compute_pps_inclusion_probs(rec["sym"], n, 0.20)
        return systematic_ordered_pps(pi, rng), pi
    if policy == "entropy":
        pi = compute_pps_inclusion_probs(rec["ent"], n, 0.20)
        return systematic_randomized_pps(pi, rng), pi
    if policy == "disagreement_only":
        score = rec["sym"] + 1e-6 * rec["ent"] + 1e-12 * rng.random(K)
        selected = np.sort(np.argsort(-score)[:n].astype(np.int64))
        # A deterministic top-k is used only as a deliberately naive comparator.
        # It supplies no design probabilities for unselected slabs.
        return selected, np.full(K, np.nan)
    if policy == "delta_read":
        pi = compute_pps_inclusion_probs(_delta_read_weights(rec), n, 0.20)
        return systematic_randomized_pps(pi, rng), pi
    if policy == "proportionator_z":
        pi = compute_pps_inclusion_probs(_delta_read_weights(rec), n, 0.20)
        return systematic_ordered_pps(pi, rng), pi
    raise ValueError(f"Unknown policy: {policy}")


def estimate_patient_gain(
    rec: dict[str, Any], sel: np.ndarray, pi: np.ndarray
) -> float:
    """Estimate a single case contrast from a retrospectively labelled record."""
    a_s, b_s, y_s = rec["a"], rec["b"], rec["y"]
    m_s = 0.5 * (a_s + b_s)
    a_tot, b_tot = float(np.sum(a_s)), float(np.sum(b_s))
    res, pis = y_s[sel] - m_s[sel], pi[sel]
    if not np.all(np.isfinite(pi) & (pi > 0) & (pi <= 1)):
        raise ValueError("positive inclusion probabilities required for every slab")
    return 2.0 * (b_tot - a_tot) * float(np.sum(res / pis))


def monte_carlo_benchmark(
    records: list[dict[str, Any]],
    budgets: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30),
    n_trials: int = 2000,
    seed: int = 42,
    *,
    include_disagreement_pps: bool = False,
    include_systematic_z: bool = False,
    include_proportionator_z: bool = False,
    include_disagreement_z: bool = False,
) -> dict[str, Any]:
    if not records or n_trials < 2 or not all(0 < b <= 1 for b in budgets):
        raise ValueError("require records, at least two trials and budgets in (0,1]")
    policies = ("uniform", "entropy", "disagreement_only", "delta_read")
    if include_disagreement_pps:
        policies = policies + ("disagreement_pps",)
    if include_systematic_z:
        policies = policies + ("systematic_z",)
    if include_proportionator_z:
        policies = policies + ("proportionator_z",)
    if include_disagreement_z:
        policies = policies + ("disagreement_z",)
    _extra_stream_id = {"systematic_z": 1, "proportionator_z": 2, "disagreement_z": 3}
    if len({round(b * 100) for b in budgets}) != len(budgets):
        raise ValueError("budgets must have distinct rounded percentages")
    for r in records:
        arrays = [np.asarray(r[k]) for k in ("a", "b", "y", "sym", "ent")]
        if any(
            a.ndim != 1
            or not a.size
            or a.shape != arrays[0].shape
            or not np.isfinite(a).all()
            or np.any(a < 0)
            for a in arrays
        ):
            raise ValueError(
                "slab arrays must have matching lengths and nonnegative finite values"
            )
    g_true = float(
        np.mean(
            [
                (float(np.sum(r["a"])) - float(np.sum(r["y"]))) ** 2
                - (float(np.sum(r["b"])) - float(np.sum(r["y"]))) ** 2
                for r in records
            ]
        )
    )
    rng = np.random.default_rng(seed)
    by_budget: dict[str, Any] = {}
    for b in budgets:
        bkey = f"{round(b * 100)}%"
        by_budget[bkey] = {}
        uni_var = None
        for pol in policies:
            # Extra baselines use independent RNG streams so existing draws stay bit-identical.
            if pol == "disagreement_pps":
                draws = np.random.default_rng([seed, round(b * 100)])
            elif pol in _extra_stream_id:
                draws = np.random.default_rng([seed, round(b * 100), _extra_stream_id[pol]])
            else:
                draws = rng
            ests = np.empty(n_trials, dtype=np.float64)
            for t in range(n_trials):
                tot = 0.0
                for r in records:
                    bn = max(1, min(r["y"].size, round(r["y"].size * b)))
                    sel, pi = select_slabs(pol, r, bn, draws)
                    if pol == "disagreement_only":
                        m_s = 0.5 * (r["a"] + r["b"])
                        y_naive = float(np.sum(m_s)) + float(
                            np.sum(r["y"][sel] - m_s[sel])
                        )
                        gh = (
                            2.0
                            * (float(np.sum(r["b"])) - float(np.sum(r["a"])))
                            * (y_naive - float(np.sum(m_s)))
                        )
                    else:
                        gh = estimate_patient_gain(r, sel, pi)
                    tot += gh
                ests[t] = tot / len(records)
            bias, var = float(np.mean(ests) - g_true), float(np.var(ests, ddof=1))
            rmse = float(np.sqrt(np.mean((ests - g_true) ** 2)))
            sign_acc = (
                float(np.mean(np.sign(ests) == np.sign(g_true)))
                if abs(g_true) > 1e-12
                else None
            )
            if pol == "uniform":
                uni_var = var
            by_budget[bkey][pol] = {
                "bias": bias,
                "std": float(np.sqrt(var)),
                "rmse": rmse,
                "sign_recovery_rate": sign_acc,
                "vrf_vs_uniform": float(uni_var / var)
                if pol != "disagreement_only" and var > 1e-18
                else None,
            }
    return {
        "n_patients": len(records),
        "n_trials": n_trials,
        "g_true_mean": g_true,
        "by_budget": by_budget,
    }
