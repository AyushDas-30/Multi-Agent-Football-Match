"""Statistical divergence, Earth Mover's Distance, correlation, and CI helpers (§20.2, §20.4)."""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np
from scipy import stats

from training.evaluation.schemas import ConfidenceInterval
from training.imitation.trainer import jensen_shannon_divergence


def aligned_probability_vectors(
    dist_p: dict[str, float],
    dist_q: dict[str, float],
    keys: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Align two sparse probability maps over fixed ordered keys."""
    vec_p = np.asarray([max(0.0, float(dist_p.get(k, 0.0))) for k in keys], dtype=np.float64)
    vec_q = np.asarray([max(0.0, float(dist_q.get(k, 0.0))) for k in keys], dtype=np.float64)
    return vec_p, vec_q


def distribution_jsd(
    dist_p: dict[str, float],
    dist_q: dict[str, float],
    keys: Sequence[str],
) -> float | None:
    """Compute base-2 JSD between two named distributions or None when either has zero mass."""
    vec_p, vec_q = aligned_probability_vectors(dist_p, dist_q, keys)
    if vec_p.sum() <= 0.0 or vec_q.sum() <= 0.0:
        return None
    return jensen_shannon_divergence(vec_p, vec_q)


def smoothed_kl_divergence(
    ref_dist: dict[str, float],
    sim_dist: dict[str, float],
    keys: Sequence[str],
    *,
    smoothing: float = 1e-4,
) -> float | None:
    """Compute KL(ref || sim) with explicit additive support smoothing (§20.2)."""
    vec_p, vec_q = aligned_probability_vectors(ref_dist, sim_dist, keys)
    if vec_p.sum() <= 0.0 or vec_q.sum() <= 0.0:
        return None
    p_s = (vec_p / vec_p.sum()) + smoothing
    q_s = (vec_q / vec_q.sum()) + smoothing
    p_s /= p_s.sum()
    q_s /= q_s.sum()
    return max(0.0, float(np.sum(p_s * np.log2(p_s / q_s))))


def earth_movers_distance_1d(
    sample_a: Sequence[float],
    sample_b: Sequence[float],
) -> float | None:
    """Compute 1D Earth Mover's Distance (Wasserstein-1) between non-empty spatial samples."""
    if not sample_a or not sample_b:
        return None
    return max(0.0, float(stats.wasserstein_distance(sample_a, sample_b)))


def pearson_correlation(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute Pearson correlation when >= 3 paired points exhibit non-zero variance."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    arr_x = np.asarray(xs, dtype=np.float64)
    arr_y = np.asarray(ys, dtype=np.float64)
    if float(np.std(arr_x)) <= 1e-9 or float(np.std(arr_y)) <= 1e-9:
        return None
    corr = float(np.corrcoef(arr_x, arr_y)[0, 1])
    if math.isnan(corr):
        return None
    return max(-1.0, min(1.0, corr))


def compute_confidence_interval(values: Sequence[float]) -> ConfidenceInterval:
    """Compute sample mean, std, and two-sided 95% Student-t confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        raise ValueError("Cannot compute ConfidenceInterval on an empty sequence.")
    mean = float(np.mean(arr))
    if n == 1:
        return ConfidenceInterval(mean=mean, std=0.0, ci95_low=mean, ci95_high=mean, n=1)
    std = float(np.std(arr, ddof=1))
    se = std / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    half_width = t_crit * se
    return ConfidenceInterval(
        mean=mean,
        std=std,
        ci95_low=mean - half_width,
        ci95_high=mean + half_width,
        n=n,
    )
