"""Shared tail probabilities, variance degrees of freedom and gene tests."""
from __future__ import annotations
import math
import numpy as np
from scipy import stats
LOG_PI = math.log(math.pi)

def satterthwaite_df(response_variance, alignment_variance, residual_df, n_draws):
    """Return float64 effective df with NumPy broadcasting and scaled weights.

    Both variance components may be zero individually, but not simultaneously.
    Scaling by their maximum avoids overflow in either a sum or a square.
    The result is not capped at residual df: it may legitimately exceed it.
    """
    if isinstance(n_draws, (bool, np.bool_)) or not isinstance(n_draws, (int, np.integer)) or n_draws < 2:
        raise ValueError("n_draws must be an integer at least two.")
    ve, vu, de = np.broadcast_arrays(
        np.asarray(response_variance, dtype=np.float64),
        np.asarray(alignment_variance, dtype=np.float64),
        np.asarray(residual_df, dtype=np.float64),
    )
    if not (np.isfinite(ve).all() and np.isfinite(vu).all() and np.isfinite(de).all()):
        raise ValueError("Variance components and residual df must be finite.")
    if np.any(ve < 0) or np.any(vu < 0) or np.any(de <= 0):
        raise ValueError("Variances must be nonnegative and residual df strictly positive.")
    scale = np.maximum(ve, vu)
    if np.any(scale == 0):
        raise ValueError("At least one variance component must be positive.")
    a, b = ve / scale, vu / scale
    denominator = a + b
    we, wu = a / denominator, b / denominator
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        result = 1.0 / (we**2 / de + wu**2 / float(n_draws - 1))
    # Exact limiting identities, without modifying a nonzero component.
    result = np.where(vu == 0, de, result)
    result = np.where(ve == 0, float(n_draws - 1), result)
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("Effective degrees of freedom are not finite and positive.")
    return np.asarray(result, dtype=np.float64)


def _two_sided_p(beta, variance, df):
    beta = np.asarray(beta, dtype=float)
    df = np.asarray(df, dtype=float)
    if df.shape == (beta.shape[0],):
        df_for_tail = df[:, None]
    elif df.shape == beta.shape:
        df_for_tail = df
    else:
        raise ValueError("df must have shape n_knots or n_knots x n_genes.")
    se = np.sqrt(variance)
    statistic = np.empty_like(beta)
    positive = se > 0
    np.divide(beta, se, out=statistic, where=positive)
    statistic[~positive & (beta == 0)] = 0.0
    statistic[~positive & (beta != 0)] = np.copysign(np.inf, beta[~positive & (beta != 0)])
    return statistic, np.clip(2 * stats.t.sf(np.abs(statistic), df_for_tail), 0.0, 1.0)


def acat_combine_pvalues(p_values: np.ndarray, *, tail_threshold: float = 1e-15) -> tuple[float, float]:
    """Return an unweighted ACAT p-value and statistic with stable small-p tails."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("ACAT requires a non-empty one-dimensional p-value vector.")
    if not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("ACAT p-values must all be finite and in [0, 1].")
    if not 0.0 < float(tail_threshold) < 0.5:
        raise ValueError("tail_threshold must be between 0 and 0.5.")
    if np.any(p == 0.0):
        return 0.0, float("inf")

    safe_p = np.minimum(p, np.nextafter(1.0, 0.0))
    lower_tail = safe_p < float(tail_threshold)
    upper_tail = (1.0 - safe_p) < float(tail_threshold)
    middle = ~(lower_tail | upper_tail)
    regular_terms = np.tan(math.pi * (0.5 - safe_p[middle]))
    upper_terms = -1.0 / (math.pi * (1.0 - safe_p[upper_tail]))
    regular_sum = math.fsum([*regular_terms.tolist(), *upper_terms.tolist()])
    tail_sum = 0.0
    if lower_tail.any():
        log_terms = -LOG_PI - np.log(safe_p[lower_tail])
        max_log = float(np.max(log_terms))
        log_tail_sum = max_log + math.log(float(np.exp(log_terms - max_log).sum(dtype=np.float64)))
        if log_tail_sum > math.log(np.finfo(np.float64).max):
            log_statistic = log_tail_sum - math.log(float(p.size))
            if log_statistic > math.log(np.finfo(np.float64).max):
                return math.exp(-log_statistic - LOG_PI), float("inf")
            statistic = math.exp(log_statistic) + regular_sum / float(p.size)
            return acat_statistic_to_pvalue(statistic), float(statistic)
        tail_sum = math.exp(log_tail_sum)
    statistic = (regular_sum + tail_sum) / float(p.size)
    combined = acat_statistic_to_pvalue(statistic)
    return float(np.clip(combined, 0.0, 1.0)), float(statistic)


def acat_statistic_to_pvalue(statistic: float) -> float:
    if math.isinf(statistic):
        return 0.0 if statistic > 0 else 1.0
    if statistic > 0.0:
        return math.atan(1.0 / statistic) / math.pi
    if statistic < 0.0:
        return 1.0 - math.atan(-1.0 / statistic) / math.pi
    return 0.5


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("BH requires a finite one-dimensional p-value vector in [0, 1].")
    order = np.argsort(p, kind="stable")
    ranked = p[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1, dtype=float)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.clip(adjusted, 0.0, 1.0)
    return restored
