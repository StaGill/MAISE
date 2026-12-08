"""Local-constant Gaussian multiscale geographically weighted regression.

Includes coefficient-specific bandwidth selection and conditional propagation
of joint coordinate draws around the fitted effect surfaces.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree


try:
    from tqdm import tqdm

    HAVE_TQDM = True
except Exception:  # pragma: no cover - tqdm is optional
    HAVE_TQDM = False


KERNEL_MODE_NAIVE = "naive"
KERNEL_MODE_BERKSON = "berkson"
VALID_KERNEL_MODES = {KERNEL_MODE_NAIVE, KERNEL_MODE_BERKSON}
DEFAULT_ADAPTIVE_BW_FRACTIONS = (0.03, 0.05, 0.08, 0.12, 0.18, 0.25)


def _as_1d_int_idx(idx, n):
    if idx is None:
        return None
    idx = np.asarray(idx, dtype=int).ravel()
    if idx.size == 0:
        return np.array([], dtype=int)
    idx = idx[(idx >= 0) & (idx < n)]
    if idx.size == 0:
        return np.array([], dtype=int)
    _, pos = np.unique(idx, return_index=True)
    return idx[np.sort(pos)]


def _progress(iterable, total=None, desc=None, show=False):
    if show and HAVE_TQDM:
        return tqdm(iterable, total=total, desc=desc, leave=False)
    return iterable


def precompute_nearest_fit_assignment(coords: np.ndarray, fit_idx: np.ndarray):
    coords = np.asarray(coords, float)
    n = coords.shape[0]
    fit_idx = _as_1d_int_idx(fit_idx, n)
    if fit_idx is None or fit_idx.size == 0:
        raise ValueError("fit_idx must be a non-empty index set.")

    fit_idx_sorted = np.asarray(fit_idx, dtype=int)
    coords_fit = coords[fit_idx_sorted]
    tree_fit = cKDTree(coords_fit)
    dist, pos = tree_fit.query(coords, k=1)
    pos = np.asarray(pos, dtype=int).ravel()
    dist = np.asarray(dist, dtype=float).ravel()
    nearest_idx = fit_idx_sorted[pos]
    return fit_idx_sorted, pos, nearest_idx, dist


def extend_beta_nearest(beta_knot: np.ndarray, nearest_pos: np.ndarray) -> np.ndarray:
    beta_knot = np.asarray(beta_knot, float).ravel()
    nearest_pos = np.asarray(nearest_pos, int).ravel()
    return beta_knot[nearest_pos]


def gaussian_kernel_2d(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        return (1.0 / (2.0 * np.pi)) * np.exp(-0.5 * r**2)


def build_adaptive_bw_candidates(
    n_eff: int,
    p: int,
    *,
    fractions: tuple[float, ...] | list[float] = DEFAULT_ADAPTIVE_BW_FRACTIONS,
    max_neighbors: int = 5000,
) -> list[int]:
    """Build subsample-aware adaptive bandwidth candidates as neighbor counts."""
    n_eff = int(n_eff)
    p = int(p)
    if n_eff < 2:
        raise ValueError("At least two observations are required to build adaptive bandwidth candidates.")
    max_k = max(1, min(n_eff - 1, int(max_neighbors)))
    nominal_min_k = max(30, 2 * p + 10)
    min_k = max(1, min(nominal_min_k, max_k))
    raw = [int(round(float(frac) * n_eff)) for frac in fractions]
    if n_eff <= nominal_min_k:
        raw.extend([30, 50, 75, 100, 150])
    candidates = sorted({int(np.clip(k, min_k, max_k)) for k in raw if np.isfinite(k)})
    if not candidates:
        candidates = [min_k]
    return candidates


def compact_cov_to_matrix(coord_cov, n: int | None = None) -> np.ndarray | None:
    """Normalize compact coordinate covariance to an ``n x 2 x 2`` PSD array.

    Supported inputs are ``n x 3`` in ``[var_x, cov_xy, var_y]`` order,
    legacy ``n x 4`` flattened covariance, or ``n x 2 x 2`` matrices.
    """
    if coord_cov is None:
        return None
    arr = np.asarray(coord_cov, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 3:
        mat = np.zeros((arr.shape[0], 2, 2), dtype=float)
        mat[:, 0, 0] = arr[:, 0]
        mat[:, 0, 1] = arr[:, 1]
        mat[:, 1, 0] = arr[:, 1]
        mat[:, 1, 1] = arr[:, 2]
    elif arr.ndim == 2 and arr.shape[1] == 4:
        mat = arr.reshape(arr.shape[0], 2, 2).astype(float, copy=False)
    elif arr.ndim == 3 and arr.shape[1:] == (2, 2):
        mat = arr.astype(float, copy=False)
    else:
        raise ValueError("coord_cov must have shape n x 3, n x 4, or n x 2 x 2.")
    if n is not None and mat.shape[0] != int(n):
        raise ValueError(f"coord_cov row count {mat.shape[0]} does not match n={n}.")
    return _project_covariances_psd(mat)


def matrix_cov_to_compact(coord_cov) -> np.ndarray:
    mat = compact_cov_to_matrix(coord_cov)
    if mat is None:
        return np.zeros((0, 3), dtype=np.float32)
    return np.column_stack([mat[:, 0, 0], mat[:, 0, 1], mat[:, 1, 1]]).astype(np.float32)


def _project_covariances_psd(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=float)
    out = np.zeros_like(mat, dtype=float)
    for i, cov in enumerate(mat):
        cov = np.asarray(cov, dtype=float)
        cov = 0.5 * (cov + cov.T)
        if not np.isfinite(cov).all():
            raise ValueError("coord_cov contains non-finite values.")
        vals, vecs = np.linalg.eigh(cov)
        vals = np.clip(vals, 0.0, None)
        out[i] = (vecs * vals) @ vecs.T
    return out


def _kernel_weights_for_neighbors(
    coords: np.ndarray,
    nbr: np.ndarray,
    i: int,
    h_i: float,
    *,
    coord_cov: np.ndarray | None = None,
    kernel_mode: str = KERNEL_MODE_NAIVE,
) -> np.ndarray:
    delta = coords[nbr] - coords[int(i)]
    if kernel_mode == KERNEL_MODE_NAIVE or coord_cov is None:
        d = np.linalg.norm(delta, axis=1)
        return gaussian_kernel_2d(d / h_i)
    if kernel_mode != KERNEL_MODE_BERKSON:
        raise ValueError(f"kernel_mode must be one of {sorted(VALID_KERNEL_MODES)}.")

    h2 = float(h_i) ** 2
    cov = coord_cov[nbr]
    cxx = h2 + cov[:, 0, 0]
    cxy = cov[:, 0, 1]
    cyy = h2 + cov[:, 1, 1]
    det = cxx * cyy - cxy * cxy
    det = np.clip(det, 1e-24, None)
    dx = delta[:, 0]
    dy = delta[:, 1]
    quad = (cyy * dx * dx - 2.0 * cxy * dx * dy + cxx * dy * dy) / det
    scale = h2 / np.sqrt(det)
    with np.errstate(over="ignore", invalid="ignore"):
        w = (1.0 / (2.0 * np.pi)) * scale * np.exp(-0.5 * quad)
    return np.where(np.isfinite(w), w, 0.0)


def alpha_adjust_per_covariate(xi: float, enp_j: float) -> float:
    if not (0 < xi < 1):
        raise ValueError("xi must be in (0,1).")
    if not np.isfinite(enp_j) or enp_j <= 0:
        return np.nan
    return float(min(max(xi / enp_j, 0.0), 1.0))


def z_or_t_critical(alpha: float, df: float, two_sided: bool = True) -> float:
    if not (0 < alpha < 1):
        raise ValueError("alpha must be in (0,1).")
    tail = alpha / 2.0 if two_sided else alpha
    p = 1.0 - tail
    if np.isfinite(df) and df > 1:
        return float(stats.t.ppf(p, df))
    return float(stats.norm.ppf(p))


def _neighbors_for_location(tree, coords, i, bw, adaptive: bool):
    u0 = coords[i]
    if adaptive:
        k = int(bw)
        if k < 5:
            k = 5
        k = min(k, coords.shape[0])
        dists, idx = tree.query(u0, k=k)
        idx = np.asarray(idx, dtype=int)
        dists = np.asarray(dists, dtype=float)
        h_i = float(np.max(dists))
        h_i = h_i if h_i > 0 else 1e-12
        return idx, h_i
    idx = tree.query_ball_point(u0, r=float(bw))
    idx = np.asarray(idx, dtype=int)
    h_i = float(bw) if float(bw) > 0 else 1e-12
    return idx, h_i


def gwr_univariate_fit(
    coords: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    bw,
    adaptive: bool = True,
    ridge: float = 1e-12,
    eval_idx=None,
    return_hat_stats: bool = True,
    show_progress: bool = False,
    progress_desc: str | None = None,
    coord_cov=None,
    kernel_mode: str = KERNEL_MODE_NAIVE,
):
    """Local-constant univariate GWR smoother for one covariate."""
    coords = np.asarray(coords, float)
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    n = coords.shape[0]
    kernel_mode = str(kernel_mode)
    if kernel_mode not in VALID_KERNEL_MODES:
        raise ValueError(f"kernel_mode must be one of {sorted(VALID_KERNEL_MODES)}.")
    coord_cov_mat = compact_cov_to_matrix(coord_cov, n=n) if kernel_mode == KERNEL_MODE_BERKSON else None
    tree = cKDTree(coords)

    beta_hat = np.full(n, np.nan)
    f_hat = np.full(n, np.nan)
    diagS = np.full(n, np.nan)
    rownorm2 = np.full(n, np.nan)

    eval_idx = _as_1d_int_idx(eval_idx, n)
    if eval_idx is None:
        eval_iter = range(n)
        total = n
    else:
        eval_iter = eval_idx
        total = int(eval_idx.size)

    it = _progress(eval_iter, total=total, desc=progress_desc, show=show_progress)
    for i in it:
        i = int(i)
        nbr, h_i = _neighbors_for_location(tree, coords, i, bw, adaptive=adaptive)
        if nbr.size == 0:
            continue

        w = _kernel_weights_for_neighbors(
            coords,
            nbr,
            i,
            h_i,
            coord_cov=coord_cov_mat,
            kernel_mode=kernel_mode,
        )
        x_n = x[nbr]
        y_n = y[nbr]

        denom = float(np.sum(w * x_n * x_n)) + float(ridge)
        if not np.isfinite(denom) or denom <= 0:
            continue

        numer = float(np.sum(w * x_n * y_n))
        b0 = numer / denom
        beta_hat[i] = b0
        f_hat[i] = x[i] * b0

        if return_hat_stats:
            s_row = x[i] * (w * x_n) / denom
            mask_self = nbr == i
            diagS[i] = float(s_row[np.where(mask_self)[0][0]]) if np.any(mask_self) else np.nan
            rownorm2[i] = float(np.sum(s_row * s_row))

    if return_hat_stats:
        return beta_hat, f_hat, diagS, rownorm2
    return beta_hat, f_hat


def gwr_aicc_from_rss(rss: float, n_eff: int, v1: float) -> float:
    if n_eff <= 0:
        return np.inf
    denom = n_eff - v1
    if denom <= 0:
        return np.inf
    sigma2 = rss / denom
    if not np.isfinite(sigma2) or sigma2 <= 0:
        return np.inf

    sigma = math.sqrt(sigma2)
    aic = 2.0 * n_eff * math.log(sigma) + n_eff * math.log(2.0 * math.pi) + n_eff
    if (n_eff - 2.0 - v1) <= 0:
        return np.inf
    return float(aic + (2.0 * v1 * (v1 + 1.0)) / (n_eff - 2.0 - v1))


def select_bw_by_aicc(
    coords: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    bw_candidates,
    adaptive: bool = True,
    fit_idx=None,
    show_progress: bool = False,
    coord_cov=None,
    kernel_mode: str = KERNEL_MODE_NAIVE,
) -> tuple[float, dict[str, Any]]:
    coords = np.asarray(coords, float)
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    n = coords.shape[0]
    fit_idx = _as_1d_int_idx(fit_idx, n)
    n_eff = n if fit_idx is None else int(fit_idx.size)

    best_bw = None
    best_aicc = np.inf
    best_v1 = np.nan
    candidate_diagnostics: list[dict[str, float | bool]] = []
    it = _progress(bw_candidates, total=len(bw_candidates), desc="select_bw_by_aicc", show=show_progress)
    for bw in it:
        _, fhat, diagS, _ = gwr_univariate_fit(
            coords,
            x,
            y,
            bw,
            adaptive=adaptive,
            eval_idx=fit_idx,
            return_hat_stats=True,
            show_progress=False,
            coord_cov=coord_cov,
            kernel_mode=kernel_mode,
        )

        if fit_idx is None:
            rss = float(np.sum((y - fhat) ** 2))
            v1 = float(np.nansum(diagS))
        else:
            ii = fit_idx
            rss = float(np.sum((y[ii] - fhat[ii]) ** 2))
            v1 = float(np.nansum(diagS[ii]))

        if not np.isfinite(v1) or v1 <= 0:
            candidate_diagnostics.append(
                {
                    "bandwidth": float(bw),
                    "rss": float(rss),
                    "v1": float(v1),
                    "aicc": np.nan,
                    "valid": False,
                }
            )
            continue
        aicc = gwr_aicc_from_rss(rss=rss, n_eff=n_eff, v1=v1)
        candidate_diagnostics.append(
            {
                "bandwidth": float(bw),
                "rss": float(rss),
                "v1": float(v1),
                "aicc": float(aicc),
                "valid": bool(np.isfinite(aicc)),
            }
        )
        if aicc < best_aicc:
            best_aicc = aicc
            best_bw = float(bw)
            best_v1 = float(v1)

    if best_bw is None:
        raise RuntimeError("Bandwidth selection failed (all candidates invalid).")
    return best_bw, {
        "aicc": best_aicc,
        "v1": best_v1,
        "n_eff": n_eff,
        "candidate_diagnostics": candidate_diagnostics,
    }


def mgwr_point_estimate(
    coords: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    adaptive: bool = True,
    bw_candidates=None,
    max_iter: int = 50,
    tol: float = 1e-5,
    verbose: bool = False,
    fit_idx=None,
    show_progress: bool = False,
    coord_cov=None,
    kernel_mode: str = KERNEL_MODE_NAIVE,
    fixed_bws=None,
) -> dict[str, Any]:
    coords = np.asarray(coords, float)
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    n, p = X.shape
    kernel_mode = str(kernel_mode)
    if kernel_mode not in VALID_KERNEL_MODES:
        raise ValueError(f"kernel_mode must be one of {sorted(VALID_KERNEL_MODES)}.")
    coord_cov_mat = compact_cov_to_matrix(coord_cov, n=n) if kernel_mode == KERNEL_MODE_BERKSON else None

    fit_idx = _as_1d_int_idx(fit_idx, n)
    if fit_idx is None or fit_idx.size == 0:
        raise ValueError("fit_idx must be provided and non-empty for nearest-knot approximation.")

    fit_idx_sorted, nearest_pos, nearest_idx, _ = precompute_nearest_fit_assignment(coords, fit_idx)
    m = int(fit_idx_sorted.size)
    if bw_candidates is None:
        if adaptive:
            bw_candidates = build_adaptive_bw_candidates(n, p)
        else:
            span = np.linalg.norm(np.max(coords, axis=0) - np.min(coords, axis=0))
            bw_candidates = np.linspace(0.05 * span, 0.30 * span, num=12).tolist()

    if fixed_bws is None:
        fixed_bw_values: list[float | None] = [None] * p
    else:
        if len(fixed_bws) != p:
            raise ValueError(f"fixed_bws must have one entry per coefficient ({p}), found {len(fixed_bws)}.")
        fixed_bw_values = []
        for value in fixed_bws:
            if value is None or (np.isscalar(value) and bool(pd.isna(value))):
                fixed_bw_values.append(None)
                continue
            value_float = float(value)
            if not np.isfinite(value_float) or value_float <= 0:
                raise ValueError("Each fixed_bws entry must be None or a finite positive value.")
            fixed_bw_values.append(value_float)

    betas_knot = np.zeros((m, p), dtype=float)
    betas = np.zeros((n, p), dtype=float)
    fitted_terms = np.zeros((n, p), dtype=float)
    bws = np.array([bw_candidates[len(bw_candidates) // 2]] * p, dtype=float)
    yhat = np.sum(fitted_terms, axis=1)
    resid = y - yhat
    bandwidth_selection_history: list[dict[str, Any]] = []
    converged = False
    iterations_run = 0

    for it in range(max_iter):
        iterations_run = int(it + 1)
        max_change = 0.0
        for j in range(p):
            y_part = fitted_terms[:, j] + resid
            if fixed_bw_values[j] is None:
                bw_j, selection_diag = select_bw_by_aicc(
                    coords,
                    X[:, j],
                    y_part,
                    bw_candidates=bw_candidates,
                    adaptive=adaptive,
                    fit_idx=fit_idx_sorted,
                    show_progress=show_progress,
                    coord_cov=coord_cov_mat,
                    kernel_mode=kernel_mode,
                )
                for candidate in selection_diag[
                    "candidate_diagnostics"
                ]:
                    bandwidth_selection_history.append(
                        {
                            "iteration": int(it + 1),
                            "covariate_index": int(j),
                            "selected_bandwidth": float(bw_j),
                            "selected_aicc": float(
                                selection_diag["aicc"]
                            ),
                            **candidate,
                        }
                    )
            else:
                bw_j = fixed_bw_values[j]
            bws[j] = bw_j
            beta_full, _, _, _ = gwr_univariate_fit(
                coords,
                X[:, j],
                y_part,
                bw_j,
                adaptive=adaptive,
                eval_idx=fit_idx_sorted,
                return_hat_stats=True,
                show_progress=False,
                coord_cov=coord_cov_mat,
                kernel_mode=kernel_mode,
            )
            beta_k = beta_full[fit_idx_sorted]
            beta_all = extend_beta_nearest(beta_k, nearest_pos)
            old_fj = fitted_terms[:, j].copy()
            betas_knot[:, j] = beta_k
            betas[:, j] = beta_all
            fitted_terms[:, j] = X[:, j] * beta_all
            yhat = np.sum(fitted_terms, axis=1)
            resid = y - yhat
            delta = np.nanmax(np.abs(fitted_terms[:, j] - old_fj))
            if np.isfinite(delta):
                max_change = max(max_change, float(delta))
        if verbose:
            rss_knots = float(np.sum(resid[fit_idx_sorted] ** 2))
            print(
                f"[iter {it + 1:02d}] max|delta f|={max_change:.6g}, "
                f"RSS_knots={rss_knots:.6g}, bws={np.round(bws, 3)}"
            )
        if max_change < tol:
            converged = True
            break

    return {
        "betas": betas,
        "betas_knot": betas_knot,
        "fitted_terms": fitted_terms,
        "yhat": yhat,
        "resid": resid,
        "bws": bws,
        "fit_idx": fit_idx_sorted,
        "n_eff": m,
        "iterations_run": iterations_run,
        "converged": converged,
        "bandwidth_selection_history": bandwidth_selection_history,
        "assignment": {"nearest_pos": nearest_pos, "nearest_idx": nearest_idx},
        "settings": {
            "adaptive": adaptive,
            "bw_candidates": bw_candidates,
            "max_iter": max_iter,
            "tol": tol,
            "kernel_mode": kernel_mode,
            "fixed_bws": fixed_bw_values,
        },
    }


def mgwr_inference_basics(
    coords: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    fit_point: dict[str, Any],
    xi: float = 0.05,
    adaptive: bool = True,
    show_progress: bool = False,
    coord_cov=None,
    kernel_mode: str = KERNEL_MODE_NAIVE,
) -> dict[str, Any]:
    coords = np.asarray(coords, float)
    X = np.asarray(X, float)
    y = np.asarray(y, float).ravel()
    _, p = X.shape
    kernel_mode = str(kernel_mode)
    if kernel_mode not in VALID_KERNEL_MODES:
        raise ValueError(f"kernel_mode must be one of {sorted(VALID_KERNEL_MODES)}.")
    coord_cov_mat = compact_cov_to_matrix(coord_cov, n=len(y)) if kernel_mode == KERNEL_MODE_BERKSON else None
    bws = np.asarray(fit_point["bws"], float).ravel()
    fitted_terms = np.asarray(fit_point["fitted_terms"], float)
    yhat = np.asarray(fit_point["yhat"], float).ravel()
    resid = np.asarray(fit_point["resid"], float).ravel()
    fit_idx = _as_1d_int_idx(fit_point.get("fit_idx", None), len(y))
    n_eff = int(fit_idx.size)
    rss_eff = float(np.sum((y[fit_idx] - yhat[fit_idx]) ** 2))

    enp_j = np.zeros(p, dtype=float)
    rownorm2_j = np.zeros(p, dtype=float)
    it = _progress(range(p), total=p, desc="ENP/trace", show=show_progress)
    for j in it:
        y_part = fitted_terms[:, j] + resid
        _, _fhat, diagS, rownorm2 = gwr_univariate_fit(
            coords,
            X[:, j],
            y_part,
            bws[j],
            adaptive=adaptive,
            eval_idx=fit_idx,
            return_hat_stats=True,
            show_progress=False,
            coord_cov=coord_cov_mat,
            kernel_mode=kernel_mode,
        )
        enp_j[j] = float(np.nansum(diagS[fit_idx]))
        rownorm2_j[j] = float(np.nansum(rownorm2[fit_idx]))

    v1 = float(np.sum(enp_j))
    df = n_eff - v1
    sigma2_hat = rss_eff / df if df > 0 else np.nan
    alpha_j = np.array([alpha_adjust_per_covariate(xi, enp) for enp in enp_j], dtype=float)
    tcrit_j = np.array([z_or_t_critical(a, df=df, two_sided=True) for a in alpha_j], dtype=float)
    return {
        "enp_j": enp_j,
        "v1": v1,
        "df": df,
        "sigma2_hat": sigma2_hat,
        "alpha_j": alpha_j,
        "tcrit_j": tcrit_j,
        "rownorm2_j": rownorm2_j,
        "n_eff": n_eff,
        "rss_eff": rss_eff,
    }


def mgwr_analytical_se(
    coords: np.ndarray,
    X: np.ndarray,
    fit_point: dict[str, Any],
    sigma2_hat: float,
    adaptive: bool = True,
    ridge: float = 1e-12,
    show_progress: bool = False,
    coord_cov=None,
    kernel_mode: str = KERNEL_MODE_NAIVE,
) -> np.ndarray:
    coords = np.asarray(coords, float)
    X = np.asarray(X, float)
    n, p = X.shape
    kernel_mode = str(kernel_mode)
    if kernel_mode not in VALID_KERNEL_MODES:
        raise ValueError(f"kernel_mode must be one of {sorted(VALID_KERNEL_MODES)}.")
    coord_cov_mat = compact_cov_to_matrix(coord_cov, n=n) if kernel_mode == KERNEL_MODE_BERKSON else None
    if not np.isfinite(sigma2_hat) or sigma2_hat <= 0:
        return np.full((n, p), np.nan)

    bws = np.asarray(fit_point["bws"], float).ravel()
    fit_idx_sorted = fit_point["fit_idx"]
    if "assignment" in fit_point and "nearest_pos" in fit_point["assignment"]:
        nearest_pos = fit_point["assignment"]["nearest_pos"]
    else:
        fit_idx_sorted, nearest_pos, _, _ = precompute_nearest_fit_assignment(coords, fit_idx_sorted)

    m = int(fit_idx_sorted.size)
    se_knot = np.zeros((m, p), dtype=float)
    tree = cKDTree(coords)
    it = _progress(range(p), total=p, desc="Analytical SE", show=show_progress)
    for j in it:
        x_j = X[:, j].ravel()
        bw = bws[j]
        for m_idx, i in enumerate(fit_idx_sorted):
            i = int(i)
            nbr, h_i = _neighbors_for_location(tree, coords, i, bw, adaptive=adaptive)
            if nbr.size == 0:
                se_knot[m_idx, j] = np.nan
                continue
            w = _kernel_weights_for_neighbors(
                coords,
                nbr,
                i,
                h_i,
                coord_cov=coord_cov_mat,
                kernel_mode=kernel_mode,
            )
            x_n = x_j[nbr]
            denom = float(np.sum(w * x_n * x_n)) + float(ridge)
            if not np.isfinite(denom) or denom <= 0:
                se_knot[m_idx, j] = np.nan
                continue
            a_row = (w * x_n) / denom
            var_b = sigma2_hat * float(np.sum(a_row * a_row))
            se_knot[m_idx, j] = math.sqrt(max(var_b, 0.0)) if np.isfinite(var_b) else np.nan

    se_beta = np.zeros((n, p), dtype=float)
    for j in range(p):
        se_beta[:, j] = se_knot[nearest_pos, j]
    return se_beta


def _resolve_regional_functionals(
    functionals,
    *,
    m: int,
    p: int,
    estimable: np.ndarray,
) -> dict[str, Any]:
    """Turn region masks into knot weights over the estimable knots.

    Each functional is ``{"coefficient": j, "terms": ((sign, mask), ...)}`` with
    boolean masks aligned to ``fit_idx``. A term contributes ``sign`` times the
    uniform mean over its estimable knots, so one term with sign 1 is a regional
    mean and ``((1, a), (-1, b))`` is the difference of two regional means.
    """
    if not isinstance(functionals, Mapping) or not functionals:
        raise ValueError("regional_functionals must be a non-empty mapping.")
    estimable = np.asarray(estimable, dtype=bool)
    names, coefficients, rows, n_knots, n_excluded = [], [], [], [], []
    for name, spec in functionals.items():
        if not isinstance(spec, Mapping) or set(spec) != {"coefficient", "terms"}:
            raise ValueError(f"Regional functional {name!r} must have exactly 'coefficient' and 'terms'.")
        coefficient = spec["coefficient"]
        if (
            isinstance(coefficient, (bool, np.bool_))
            or not isinstance(coefficient, (int, np.integer))
            or not 0 <= int(coefficient) < p
        ):
            raise ValueError(f"Regional functional {name!r} has an invalid coefficient index.")
        terms = list(spec["terms"])
        if not terms:
            raise ValueError(f"Regional functional {name!r} has no terms.")
        row = np.zeros(m, dtype=float)
        used = 0
        excluded = 0
        for term in terms:
            if len(term) != 2:
                raise ValueError(f"Regional functional {name!r} terms must be (sign, mask) pairs.")
            sign = float(term[0])
            mask = np.asarray(term[1])
            if not np.isfinite(sign) or sign == 0.0:
                raise ValueError(f"Regional functional {name!r} has a zero or non-finite sign.")
            if mask.dtype != bool or mask.shape != (m,):
                raise ValueError(f"Regional functional {name!r} masks must be boolean with length {m}.")
            usable = mask & estimable
            if not usable.any():
                raise ValueError(f"Regional functional {name!r} has a term with no estimable knots.")
            row += sign * usable / float(usable.sum())
            used += int(usable.sum())
            excluded += int(np.sum(mask & ~estimable))
        names.append(str(name))
        coefficients.append(int(coefficient))
        rows.append(row)
        n_knots.append(used)
        n_excluded.append(excluded)
    return {
        "names": tuple(names),
        "coefficient": np.asarray(coefficients, dtype=int),
        "weights_knot": np.vstack(rows),
        "n_knots": np.asarray(n_knots, dtype=int),
        "n_excluded_nonestimable": np.asarray(n_excluded, dtype=int),
    }


def mgwr_regional_response_variance(
    coords: np.ndarray,
    X: np.ndarray,
    fit_point: dict[str, Any],
    weights_knot: np.ndarray,
    coefficients,
    *,
    sigma2_hat: float | None = None,
    adaptive: bool | None = None,
    ridge: float = 1e-12,
) -> np.ndarray:
    """Response variance of linear functionals of the knot coefficients.

    Row f of ``weights_knot`` (F x m, aligned to ``fit_point['fit_idx']``)
    defines theta_f = sum_m a_fm beta_j(m) with ``j = coefficients[f]``. Each
    knot estimate is the univariate local-constant smoother used by
    ``mgwr_analytical_se``, beta_j(m) = sum_i l_mi y_i with
    l_mi = w_mi x_ij / (sum_k w_mk x_kj^2 + ridge), so
    Var(theta_f) = sigma2_hat * sum_i (sum_m a_fm l_mi)^2. Overlapping
    neighbourhoods therefore contribute their cross covariance, and a row with a
    single unit weight reproduces the legacy squared standard error at that knot.
    """
    coords = np.asarray(coords, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if coords.shape != (n, 2):
        raise ValueError("coords must have shape n x 2 with the same n as X.")
    settings = dict(fit_point.get("settings", {}))
    if str(settings.get("kernel_mode", KERNEL_MODE_NAIVE)) != KERNEL_MODE_NAIVE:
        raise ValueError("Regional response variance requires a naive-kernel point fit.")
    if adaptive is None:
        adaptive = bool(settings.get("adaptive", True))
    fit_idx = np.asarray(fit_point["fit_idx"], dtype=int).ravel()
    m = int(fit_idx.size)
    bws = np.asarray(fit_point["bws"], dtype=float).ravel()
    if bws.shape != (p,):
        raise ValueError("fit_point['bws'] must contain one bandwidth per coefficient.")
    if sigma2_hat is None:
        sigma2_hat = fit_point.get("sigma2_hat", np.nan)
    sigma2_hat = float(sigma2_hat)
    if not np.isfinite(sigma2_hat) or sigma2_hat <= 0:
        raise ValueError("sigma2_hat must be finite and positive.")
    weights_knot = np.asarray(weights_knot, dtype=float)
    coefficients = np.asarray(coefficients, dtype=int).ravel()
    if weights_knot.ndim != 2 or weights_knot.shape[1] != m or not np.isfinite(weights_knot).all():
        raise ValueError("weights_knot must be a finite F x m array aligned to fit_idx.")
    if coefficients.shape != (weights_knot.shape[0],) or np.any((coefficients < 0) | (coefficients >= p)):
        raise ValueError("coefficients must give one valid coefficient index per functional.")

    tree = cKDTree(coords)
    smoother = np.zeros((weights_knot.shape[0], n), dtype=float)
    for j in np.unique(coefficients):
        rows = np.flatnonzero(coefficients == j)
        x_j = X[:, j]
        for m_idx in np.flatnonzero(np.any(weights_knot[rows] != 0.0, axis=0)):
            i = int(fit_idx[m_idx])
            nbr, h_i = _neighbors_for_location(tree, coords, i, bws[j], adaptive=adaptive)
            if nbr.size == 0:
                raise RuntimeError(f"Fit position {m_idx} has an empty neighbourhood.")
            w = _kernel_weights_for_neighbors(coords, nbr, i, h_i)
            x_n = x_j[nbr]
            denom = float(np.sum(w * x_n * x_n)) + float(ridge)
            if not np.isfinite(denom) or denom <= 0:
                raise RuntimeError(f"Fit position {m_idx} has a nonpositive smoother denominator.")
            smoother[np.ix_(rows, nbr)] += weights_knot[rows, m_idx][:, None] * ((w * x_n) / denom)[None, :]
    return sigma2_hat * np.sum(smoother * smoother, axis=1)


def mgwr_fit(
    coords: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    xi: float = 0.05,
    adaptive: bool = True,
    bw_candidates=None,
    max_iter: int = 50,
    tol: float = 1e-5,
    verbose: bool = False,
    fit_idx=None,
    show_progress: bool = True,
    coord_cov=None,
    kernel_mode: str = KERNEL_MODE_NAIVE,
    fixed_bws=None,
) -> dict[str, Any]:
    """Fit a local-constant Gaussian MGWR model."""
    kernel_mode = str(kernel_mode)
    if kernel_mode not in VALID_KERNEL_MODES:
        raise ValueError(f"kernel_mode must be one of {sorted(VALID_KERNEL_MODES)}.")
    coord_cov_mat = compact_cov_to_matrix(coord_cov, n=np.asarray(coords).shape[0]) if kernel_mode == KERNEL_MODE_BERKSON else None
    fit_point = mgwr_point_estimate(
        coords=coords,
        X=X,
        y=y,
        adaptive=adaptive,
        bw_candidates=bw_candidates,
        max_iter=max_iter,
        tol=tol,
        verbose=verbose,
        fit_idx=fit_idx,
        show_progress=show_progress,
        coord_cov=coord_cov_mat,
        kernel_mode=kernel_mode,
        fixed_bws=fixed_bws,
    )
    infer = mgwr_inference_basics(
        coords=coords,
        X=X,
        y=y,
        fit_point=fit_point,
        xi=xi,
        adaptive=adaptive,
        show_progress=show_progress,
        coord_cov=coord_cov_mat,
        kernel_mode=kernel_mode,
    )
    out = dict(fit_point)
    out.update(infer)
    out["se_beta"] = mgwr_analytical_se(
        coords=coords,
        X=X,
        fit_point=fit_point,
        sigma2_hat=infer["sigma2_hat"],
        adaptive=adaptive,
        show_progress=show_progress,
        coord_cov=coord_cov_mat,
        kernel_mode=kernel_mode,
    )
    out["settings"] = {
        "xi": xi,
        "adaptive": adaptive,
        "bw_candidates": fit_point.get("settings", {}).get("bw_candidates", bw_candidates),
        "max_iter": max_iter,
        "tol": tol,
        "fit_idx": None if fit_idx is None else np.asarray(fit_idx, int),
        "approximation": "nearest-knot extension",
        "local_model": "local constant",
        "kernel": "2D Gaussian",
        "kernel_mode": kernel_mode,
        "fixed_bws": fit_point.get("settings", {}).get("fixed_bws"),
        "coordinate_uncertainty": "berkson_expected_gaussian" if kernel_mode == KERNEL_MODE_BERKSON else "none",
        "se_method": "analytical",
    }
    return out


def mgwr_selection_conditioned_alignment_uq(
    coords: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    fit_point: dict[str, Any],
    coordinate_draws,
    *,
    adaptive: bool | None = None,
    spot_ids=None,
    coordinate_draw_spot_ids=None,
    fixed_coord_mask=None,
    fixed_coord_atol: float = 1e-12,
    condition_number_max: float = 1e12,
    ill_conditioned_policy: str = "raise",
    target_chunk_size: int = 256,
    show_progress: bool = False,
    snapshot_prefixes=None,
    progress_every: int = 0,
    regional_functionals=None,
) -> dict[str, Any]:
    """Add first-order alignment variance to a frozen naive MGWR fit.

    This is a bandwidth-conditioned approximation: the canonical coefficient
    estimates, fitting sites, and selected or prespecified bandwidths are not
    changed. For adaptive fits, the neighbor count is fixed while every coordinate
    draw recomputes neighbor identities and the corresponding kth-neighbor
    radius. Joint coordinate draws may be supplied as a ``B x n x 2`` array or
    as a one-pass iterable of ``n x 2`` arrays. Optional ``snapshot_prefixes``
    returns independent online-moment snapshots in ``prefix_results`` during
    that single traversal. The default return contract is unchanged. Snapshot
    timings include canonical setup and snapshot materialization; they are
    cumulative/incremental elapsed times, not independent repeat-run timings.
    No draw-level disk checkpoint or resume is introduced.

    The existing response uncertainty is retained coefficient by coefficient:
    ``var_total_j = se_legacy_j**2 + var_alignment_j``. The off-diagonal
    alignment covariance is returned as a diagnostic, but this function does
    not construct or claim a full legacy response covariance matrix.

    Optional ``regional_functionals`` (see ``_resolve_regional_functionals``)
    adds a ``regional`` entry for regional means and contrasts of the knot
    coefficients. Every draw's first-order shift ``H_m^{-1} s_m`` is projected
    onto each functional, so the alignment variance is the sample variance of
    those projections across draws and keeps the covariance between knots. The
    response variance comes from ``mgwr_regional_response_variance`` and needs
    ``fit_point['sigma2_hat']``. Knots that are not alignment-estimable are
    dropped from each region before its weights are normalized. Without
    ``regional_functionals`` the returned contract is unchanged.
    """

    started = time.monotonic()
    if isinstance(progress_every, (bool, np.bool_)) or not isinstance(progress_every, (int, np.integer)) or progress_every < 0:
        raise ValueError("progress_every must be a nonnegative integer.")
    prefixes = () if snapshot_prefixes is None else tuple(snapshot_prefixes)
    if snapshot_prefixes is not None and (not prefixes or any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 2
        for value in prefixes) or tuple(sorted(set(prefixes))) != prefixes):
        raise ValueError("snapshot_prefixes must be strictly increasing unique integer counts >= 2.")
    snapshots = {}
    previous_snapshot_seconds = 0.0

    coords = np.asarray(coords, dtype=float)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coords must have shape n x 2.")
    if X.ndim != 2 or X.shape[0] != coords.shape[0]:
        raise ValueError("X must have shape n x p with the same n as coords.")
    n, p = X.shape
    if p < 1:
        raise ValueError("X must contain at least one coefficient column.")
    if y.shape != (n,):
        raise ValueError("y must have length n.")
    if not np.isfinite(coords).all() or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("coords, X, and y must be finite.")
    if not np.isfinite(condition_number_max) or condition_number_max <= 1.0:
        raise ValueError("condition_number_max must be finite and greater than 1.")
    if ill_conditioned_policy not in {"raise", "nan"}:
        raise ValueError("ill_conditioned_policy must be 'raise' or 'nan'.")
    if not np.isfinite(fixed_coord_atol) or fixed_coord_atol < 0:
        raise ValueError("fixed_coord_atol must be finite and nonnegative.")
    if (
        isinstance(target_chunk_size, (bool, np.bool_))
        or int(target_chunk_size) != target_chunk_size
        or int(target_chunk_size) < 1
    ):
        raise ValueError("target_chunk_size must be a positive integer.")
    target_chunk_size = int(target_chunk_size)

    if (spot_ids is None) != (coordinate_draw_spot_ids is None):
        raise ValueError("spot_ids and coordinate_draw_spot_ids must be provided together.")
    if spot_ids is not None:
        spot_ids = np.asarray(spot_ids, dtype=str).ravel()
        draw_spot_ids = np.asarray(coordinate_draw_spot_ids, dtype=str).ravel()
        if spot_ids.shape != (n,) or draw_spot_ids.shape != (n,):
            raise ValueError("spot ID vectors must each have length n.")
        if np.unique(spot_ids).size != n or np.unique(draw_spot_ids).size != n:
            raise ValueError("spot ID vectors must be unique.")
        if not np.array_equal(spot_ids, draw_spot_ids):
            raise ValueError("Coordinate-draw spot IDs must exactly match canonical row order.")

    if fixed_coord_mask is not None:
        fixed_coord_mask = np.asarray(fixed_coord_mask, dtype=bool).ravel()
        if fixed_coord_mask.shape != (n,):
            raise ValueError("fixed_coord_mask must have length n.")

    settings = dict(fit_point.get("settings", {}))
    kernel_mode = str(settings.get("kernel_mode", KERNEL_MODE_NAIVE))
    if kernel_mode != KERNEL_MODE_NAIVE:
        raise ValueError("Selection-conditioned alignment UQ requires a frozen naive point fit.")
    if adaptive is None:
        adaptive = bool(settings.get("adaptive", True))
    else:
        adaptive = bool(adaptive)
        if "adaptive" in settings and adaptive != bool(settings["adaptive"]):
            raise ValueError("adaptive does not match the frozen point-fit setting.")
    if not bool(fit_point.get("converged", False)):
        raise ValueError("Selection-conditioned alignment UQ requires a converged point fit.")
    raw_fit_idx = np.asarray(fit_point.get("fit_idx"))
    if raw_fit_idx.ndim != 1 or raw_fit_idx.size == 0 or not np.issubdtype(raw_fit_idx.dtype, np.integer):
        raise ValueError("fit_point must contain a non-empty one-dimensional integer fit_idx.")
    fit_idx = raw_fit_idx.astype(int, copy=False)
    if np.any((fit_idx < 0) | (fit_idx >= n)) or np.unique(fit_idx).size != fit_idx.size:
        raise ValueError("fit_idx must be unique and within [0, n).")
    m = int(fit_idx.size)
    targets = coords[fit_idx]

    bws = np.asarray(fit_point.get("bws"), dtype=float).ravel()
    if bws.shape != (p,) or not np.isfinite(bws).all() or np.any(bws <= 0):
        raise ValueError("fit_point['bws'] must contain one finite positive bandwidth per coefficient.")
    if adaptive and not np.allclose(bws, np.round(bws), rtol=0.0, atol=1e-10):
        raise ValueError("Adaptive selected bandwidths must be integer neighbor counts.")
    if adaptive and np.any(np.round(bws).astype(int) < 5):
        raise ValueError("Adaptive selected bandwidths must contain at least five neighbors.")
    if adaptive and np.any(np.round(bws).astype(int) > n):
        raise ValueError("Adaptive selected bandwidths cannot exceed the observation count.")

    fixed_bws = settings.get("fixed_bws")
    fixed_mask = np.zeros(p, dtype=bool)
    if fixed_bws is not None:
        if len(fixed_bws) != p:
            raise ValueError("fit_point settings.fixed_bws must have one entry per coefficient.")
        for j, value in enumerate(fixed_bws):
            if value is None or (np.isscalar(value) and bool(pd.isna(value))):
                continue
            value_float = float(value)
            if not np.isfinite(value_float) or value_float <= 0:
                raise ValueError("fit_point settings.fixed_bws entries must be finite and positive.")
            if not np.isclose(value_float, bws[j], rtol=0.0, atol=1e-10):
                raise ValueError(
                    "fit_point settings.fixed_bws must match the frozen point-fit bandwidths."
                )
            fixed_mask[j] = True
    if bool(fixed_mask.all()):
        bandwidth_conditioning = "fixed_prespecified"
    elif bool(fixed_mask.any()):
        bandwidth_conditioning = "mixed_fixed_and_aicc_selected"
    else:
        bandwidth_conditioning = "aicc_selected"

    beta_knot = fit_point.get("betas_knot")
    if beta_knot is None:
        beta_full = np.asarray(fit_point.get("betas"), dtype=float)
        if beta_full.shape != (n, p):
            raise ValueError("fit_point must contain betas_knot (m x p) or betas (n x p).")
        beta_knot = beta_full[fit_idx]
    beta_knot = np.asarray(beta_knot, dtype=float)
    if beta_knot.shape != (m, p) or not np.isfinite(beta_knot).all():
        raise ValueError("fit_point['betas_knot'] must be a finite m x p array aligned to fit_idx.")

    legacy_se = np.asarray(fit_point.get("se_beta"), dtype=float)
    if legacy_se.shape == (n, p):
        legacy_se_knot = legacy_se[fit_idx]
    elif legacy_se.shape == (m, p):
        legacy_se_knot = legacy_se
    else:
        raise ValueError("fit_point['se_beta'] must have shape n x p or m x p.")
    if not np.isfinite(legacy_se_knot).all() or np.any(legacy_se_knot < 0):
        raise ValueError("Legacy standard errors at fitting sites must be finite and nonnegative.")
    df = float(fit_point.get("df", np.nan))
    if not np.isfinite(df) or df <= 0:
        raise ValueError("fit_point['df'] must be finite and positive.")
    if regional_functionals is not None:
        _resolve_regional_functionals(regional_functionals, m=m, p=p, estimable=np.ones(m, dtype=bool))
        regional_sigma2_hat = float(fit_point.get("sigma2_hat", np.nan))
        if not np.isfinite(regional_sigma2_hat) or regional_sigma2_hat <= 0:
            raise ValueError("Regional functionals require a finite positive fit_point['sigma2_hat'].")

    def target_neighbors_and_weights(
        tree: cKDTree,
        draw_coords: np.ndarray,
        target: np.ndarray,
        bw: float,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        if adaptive:
            k = int(round(bw))
            distances, neighbors = tree.query(target, k=k)
            neighbors = np.atleast_1d(np.asarray(neighbors, dtype=int))
            distances = np.atleast_1d(np.asarray(distances, dtype=float))
            radius = float(np.max(distances))
        else:
            radius = float(bw)
            neighbors = np.asarray(tree.query_ball_point(target, r=radius), dtype=int)
            if neighbors.size == 0:
                raise RuntimeError("A frozen fixed-radius bandwidth produced an empty neighborhood.")
            distances = np.linalg.norm(draw_coords[neighbors] - target, axis=1)
        if not np.isfinite(radius) or radius <= 0:
            raise RuntimeError("The selected neighborhood produced a nonpositive or nonfinite radius.")
        weights = gaussian_kernel_2d(distances / radius)
        if not np.isfinite(weights).all() or float(np.sum(weights)) <= 0:
            raise RuntimeError("Kernel weights are non-finite or have zero total weight.")
        return neighbors, weights, radius

    def adaptive_neighbors_and_weights(
        tree: cKDTree,
        query_targets: np.ndarray,
        bw: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = int(round(bw))
        distances, neighbors = tree.query(query_targets, k=k)
        distances = np.asarray(distances, dtype=float)
        neighbors = np.asarray(neighbors, dtype=int)
        if distances.ndim == 1:
            distances = distances[None, :]
            neighbors = neighbors[None, :]
        radius = distances[:, -1]
        if np.any(~np.isfinite(radius)) or np.any(radius <= 0):
            raise RuntimeError("An adaptive draw produced a nonpositive or nonfinite kth-neighbor radius.")
        weights = gaussian_kernel_2d(distances / radius[:, None])
        if np.any(~np.isfinite(weights)) or np.any(np.sum(weights, axis=1) <= 0):
            raise RuntimeError("Adaptive kernel weights are non-finite or have zero total weight.")
        return neighbors, weights, radius

    canonical_tree = cKDTree(coords)
    sensitivity = np.zeros((m, p, p), dtype=float)
    canonical_radius = np.zeros((m, p), dtype=float)
    if adaptive:
        for j, bw in enumerate(bws):
            for start in range(0, m, target_chunk_size):
                stop = min(start + target_chunk_size, m)
                neighbors, weights, radius = adaptive_neighbors_and_weights(
                    canonical_tree,
                    targets[start:stop],
                    bw,
                )
                x_neighbors = X[neighbors]
                sensitivity[start:stop, j, :] = np.einsum(
                    "ck,ck,ckp->cp",
                    weights,
                    x_neighbors[:, :, j],
                    x_neighbors,
                    optimize=True,
                )
                canonical_radius[start:stop, j] = radius
    else:
        for location_pos, target in enumerate(targets):
            for j, bw in enumerate(bws):
                neighbors, weights, radius = target_neighbors_and_weights(canonical_tree, coords, target, bw)
                x_j = X[neighbors, j]
                sensitivity[location_pos, j, :] = np.sum(
                    (weights * x_j)[:, None] * X[neighbors, :],
                    axis=0,
                )
                canonical_radius[location_pos, j] = radius

    singular_values = np.linalg.svd(sensitivity, compute_uv=False)
    condition_number = np.full(m, np.inf, dtype=float)
    np.divide(
        singular_values[:, 0],
        singular_values[:, -1],
        out=condition_number,
        where=singular_values[:, -1] > 0,
    )
    rank_tolerance = np.finfo(float).eps * max(p, p) * singular_values[:, [0]]
    sensitivity_rank = np.sum(singular_values > rank_tolerance, axis=1).astype(int)
    bad_condition = ~np.isfinite(condition_number) | (condition_number > float(condition_number_max))
    if np.any(bad_condition) and ill_conditioned_policy == "raise":
        first = int(np.flatnonzero(bad_condition)[0])
        raise np.linalg.LinAlgError(
            "Selection-conditioned sensitivity matrix is singular or ill-conditioned "
            f"at fit position {first} (condition_number={condition_number[first]:.6g})."
        )

    regional = None
    regional_shifts: list[np.ndarray] = []
    if regional_functionals is not None:
        regional = _resolve_regional_functionals(regional_functionals, m=m, p=p, estimable=~bad_condition)
        regional["estimate"] = np.einsum(
            "fm,mf->f", regional["weights_knot"], beta_knot[:, regional["coefficient"]]
        )
        regional["response_variance"] = mgwr_regional_response_variance(
            coords,
            X,
            fit_point,
            regional["weights_knot"],
            regional["coefficient"],
            sigma2_hat=regional_sigma2_hat,
            adaptive=adaptive,
        )
        # Functional f's shift in a draw is sum_m a_fm e_j' H_m^{-1} s_m, so the
        # weighted H^{-1} rows are fixed and each draw needs one contraction.
        sensitivity_inverse = np.zeros((m, p, p), dtype=float)
        sensitivity_inverse[~bad_condition] = np.linalg.inv(sensitivity[~bad_condition])
        regional_projection = (
            regional["weights_knot"][:, :, None]
            * np.swapaxes(sensitivity_inverse[:, regional["coefficient"], :], 0, 1)
        )

    if isinstance(coordinate_draws, np.ndarray):
        draws_array = np.asarray(coordinate_draws, dtype=float)
        if draws_array.ndim != 3 or draws_array.shape[1:] != (n, 2):
            raise ValueError("coordinate_draws array must have shape B x n x 2.")
        draw_iterator = iter(draws_array)
        draw_total = int(draws_array.shape[0])
    else:
        draw_iterator = iter(coordinate_draws)
        draw_total = None

    def finish_prefix(score_mean, score_m2, draw_radius_mean, n_draws):
        if n_draws < 2:
            raise ValueError("At least two joint coordinate draws are required.")

        score_covariance = score_m2 / (n_draws - 1)
        if not np.isfinite(score_covariance).all():
            raise RuntimeError("Score covariance contains non-finite values.")
        alignment_covariance_knot = np.full_like(score_covariance, np.nan)
        mean_uncentered_delta_knot = np.full_like(score_mean, np.nan)
        solve_residual = np.full(m, np.nan, dtype=float)
        for location_pos in range(m):
            if bad_condition[location_pos]:
                continue
            h = sensitivity[location_pos]
            b = score_covariance[location_pos]
            left = np.linalg.solve(h, b)
            covariance = np.linalg.solve(h, left.T).T
            asymmetry = float(np.max(np.abs(covariance - covariance.T)))
            covariance_norm = max(float(np.max(np.abs(covariance))), np.finfo(float).eps)
            if asymmetry > 1e-10 * covariance_norm:
                raise RuntimeError(
                    "Alignment covariance is materially asymmetric before numerical symmetrization "
                    f"at fit position {location_pos}."
                )
            covariance = 0.5 * (covariance + covariance.T)
            alignment_covariance_knot[location_pos] = covariance
            mean_uncentered_delta_knot[location_pos] = np.linalg.solve(h, score_mean[location_pos])
            reconstructed = h @ mean_uncentered_delta_knot[location_pos]
            scale = max(float(np.linalg.norm(score_mean[location_pos])), 1.0)
            solve_residual[location_pos] = float(np.linalg.norm(reconstructed - score_mean[location_pos]) / scale)

        estimable_knot = ~bad_condition
        min_eigenvalue = np.full(m, np.nan, dtype=float)
        min_eigenvalue[estimable_knot] = np.linalg.eigvalsh(
            alignment_covariance_knot[estimable_knot]
        )[:, 0]
        covariance_scale = np.maximum(
            np.abs(np.trace(alignment_covariance_knot, axis1=1, axis2=2)),
            np.finfo(float).eps,
        )
        materially_non_psd = estimable_knot & (min_eigenvalue < -1e-10 * covariance_scale)
        if np.any(materially_non_psd):
            first = int(np.flatnonzero(materially_non_psd)[0])
            raise RuntimeError(
                "Alignment covariance is not positive semidefinite beyond numerical tolerance "
                f"at fit position {first}."
            )

        alignment_variance_knot = np.maximum(
            np.diagonal(alignment_covariance_knot, axis1=1, axis2=2),
            0.0,
        )
        alignment_se_knot = np.sqrt(alignment_variance_knot)
        total_variance_knot = legacy_se_knot**2 + alignment_variance_knot
        total_se_knot = np.sqrt(total_variance_knot)
        if (
            not np.isfinite(total_se_knot[estimable_knot]).all()
            or np.any(total_se_knot[estimable_knot] <= 0)
        ):
            raise RuntimeError("Total standard errors must be finite and positive.")
        t_total_knot = beta_knot / total_se_knot
        p_total_knot = 2.0 * stats.t.sf(np.abs(t_total_knot), df=df)
        p_total_knot = np.clip(p_total_knot, np.finfo(float).tiny, 1.0)
        neg_log10_p_total_knot = -np.log10(p_total_knot)

        _, expected_nearest_pos, _, _ = precompute_nearest_fit_assignment(coords, fit_idx)
        if "assignment" in fit_point and "nearest_pos" in fit_point["assignment"]:
            nearest_pos = np.asarray(fit_point["assignment"]["nearest_pos"], dtype=int).ravel()
            if nearest_pos.shape != (n,) or np.any((nearest_pos < 0) | (nearest_pos >= m)):
                raise ValueError("fit_point assignment.nearest_pos is invalid.")
            if not np.array_equal(nearest_pos, expected_nearest_pos):
                raise ValueError("fit_point assignment.nearest_pos does not match canonical coordinates and fit_idx.")
        else:
            nearest_pos = expected_nearest_pos

        result = {
            "beta_knot": beta_knot.copy(),
            "beta": beta_knot[nearest_pos],
            "fit_idx": fit_idx,
            "bws": bws.copy(),
            "n_draws": int(n_draws),
            "sensitivity_knot": sensitivity,
            "sensitivity_condition_number": condition_number,
            "sensitivity_singular_values": singular_values,
            "sensitivity_rank": sensitivity_rank,
            "alignment_uq_estimable_knot": estimable_knot,
            "canonical_radius_knot": canonical_radius,
            "mean_draw_radius_knot": draw_radius_mean,
            "score_mean_knot": score_mean,
            "score_covariance_knot": score_covariance,
            "mean_uncentered_delta_knot": mean_uncentered_delta_knot,
            "alignment_covariance_knot": alignment_covariance_knot,
            "alignment_variance_knot": alignment_variance_knot,
            "alignment_se_knot": alignment_se_knot,
            "legacy_se_knot": legacy_se_knot,
            "total_variance_knot": total_variance_knot,
            "total_se_knot": total_se_knot,
            "t_total_knot": t_total_knot,
            "p_total_knot": p_total_knot,
            "neg_log10_p_total_knot": neg_log10_p_total_knot,
            "alignment_covariance": alignment_covariance_knot[nearest_pos],
            "alignment_se": alignment_se_knot[nearest_pos],
            "legacy_se": legacy_se_knot[nearest_pos],
            "total_se": total_se_knot[nearest_pos],
            "t_total": t_total_knot[nearest_pos],
            "p_total": p_total_knot[nearest_pos],
            "neg_log10_p_total": neg_log10_p_total_knot[nearest_pos],
            "mean_uncentered_delta": mean_uncentered_delta_knot[nearest_pos],
            "solve_residual": solve_residual,
            "settings": {
                "method": "selection_conditioned_first_order_alignment_variance_augmentation",
                "point_estimate": "frozen_naive_mgwr_backfitting",
                "bandwidth_conditioning": bandwidth_conditioning,
                "response_variance": "legacy_marginal_analytical_se_squared",
                "cross_covariance": "fixed_zero",
                "adaptive": adaptive,
                "adaptive_draw_contract": (
                    "fixed_selected_neighbor_count_recompute_neighbor_identity_and_kth_radius"
                    if adaptive
                    else "fixed_physical_radius_recompute_membership"
                ),
                "score_centering": "online_sample_mean",
                "sensitivity": "canonical_naive_kernel_fixed_across_draws",
                "condition_number_max": float(condition_number_max),
                "ill_conditioned_policy": ill_conditioned_policy,
                "target_chunk_size": int(target_chunk_size),
                "residual_df": df,
                "spot_order_validated": spot_ids is not None,
                "fixed_coordinate_rows_validated": fixed_coord_mask is not None,
            },
        }
        if regional is not None:
            shifts = np.vstack(regional_shifts[:n_draws])
            # Shifting by the first draw makes identical draws give exactly zero.
            alignment_variance = np.var(shifts - shifts[0], axis=0, ddof=1)
            result["regional"] = {
                "names": regional["names"],
                "coefficient": regional["coefficient"].copy(),
                "weights_knot": regional["weights_knot"].copy(),
                "n_knots": regional["n_knots"].copy(),
                "n_excluded_nonestimable": regional["n_excluded_nonestimable"].copy(),
                "estimate": regional["estimate"].copy(),
                "response_variance": regional["response_variance"].copy(),
                "alignment_shift_draws": shifts,
                "alignment_mean_shift": shifts.mean(axis=0),
                "alignment_variance": alignment_variance,
                "total_variance": regional["response_variance"] + alignment_variance,
                "settings": {
                    "weights": "uniform_over_alignment_estimable_region_knots_per_term",
                    "response_variance": "legacy_univariate_smoother_linear_functional",
                    "alignment_variance": "sample_variance_of_projected_first_order_shift_across_draws",
                    "cross_covariance": "fixed_zero",
                },
            }
        return result


    score_mean = np.zeros((m, p), dtype=float)
    score_m2 = np.zeros((m, p, p), dtype=float)
    draw_radius_mean = np.zeros((m, p), dtype=float)
    n_draws = 0
    iterator = _progress(draw_iterator, total=draw_total, desc="Alignment-UQ score draws", show=show_progress)
    for draw_number, draw_coords in enumerate(iterator, start=1):
        draw_coords = np.asarray(draw_coords, dtype=float)
        if draw_coords.shape != (n, 2):
            raise ValueError(f"Coordinate draw {draw_number} must have shape n x 2.")
        if not np.isfinite(draw_coords).all():
            raise ValueError(f"Coordinate draw {draw_number} contains non-finite values.")
        if fixed_coord_mask is not None and not np.allclose(
            draw_coords[fixed_coord_mask],
            coords[fixed_coord_mask],
            rtol=0.0,
            atol=float(fixed_coord_atol),
        ):
            raise ValueError(f"Coordinate draw {draw_number} moves rows declared fixed.")

        draw_tree = cKDTree(draw_coords)
        score = np.zeros((m, p), dtype=float)
        radii = np.zeros((m, p), dtype=float)
        if adaptive:
            for j, bw in enumerate(bws):
                for start in range(0, m, target_chunk_size):
                    stop = min(start + target_chunk_size, m)
                    neighbors, weights, radius = adaptive_neighbors_and_weights(
                        draw_tree,
                        targets[start:stop],
                        bw,
                    )
                    x_neighbors = X[neighbors]
                    residual = y[neighbors] - np.einsum(
                        "ckp,cp->ck",
                        x_neighbors,
                        beta_knot[start:stop],
                        optimize=True,
                    )
                    score[start:stop, j] = np.sum(
                        weights * x_neighbors[:, :, j] * residual,
                        axis=1,
                    )
                    radii[start:stop, j] = radius
        else:
            for location_pos, target in enumerate(targets):
                theta = beta_knot[location_pos]
                for j, bw in enumerate(bws):
                    neighbors, weights, radius = target_neighbors_and_weights(draw_tree, draw_coords, target, bw)
                    residual = y[neighbors] - X[neighbors] @ theta
                    score[location_pos, j] = np.sum(weights * X[neighbors, j] * residual)
                    radii[location_pos, j] = radius

        n_draws += 1
        score_difference = score - score_mean
        score_mean += score_difference / n_draws
        score_m2 += np.einsum("mi,mj->mij", score_difference, score - score_mean)
        draw_radius_mean += (radii - draw_radius_mean) / n_draws
        if regional is not None:
            regional_shifts.append(np.einsum("fmp,mp->f", regional_projection, score))

        if prefixes and n_draws in prefixes:
            # Online accumulators continue changing. Freeze only these three
            # inputs; all covariance/SE/extension arithmetic is identical to
            # the default standalone completion path below.
            snapshot = finish_prefix(score_mean.copy(), score_m2.copy(), draw_radius_mean.copy(), n_draws)
            # Snapshots are independently reviewable: even canonical arrays
            # must not alias another returned prefix or caller fit state.
            snapshot = {key: value.copy() if isinstance(value, np.ndarray) else value
                        for key, value in snapshot.items()}
            elapsed = time.monotonic() - started
            snapshot["timing"] = {"cumulative_seconds": elapsed,
                                  "incremental_seconds": elapsed - previous_snapshot_seconds,
                                  "mode": "single_stream_nested_prefix"}
            previous_snapshot_seconds = elapsed
            snapshots[n_draws] = snapshot
        if progress_every and (n_draws % progress_every == 0):
            print(f"Alignment-UQ: completed {n_draws} joint draws; elapsed={time.monotonic()-started:.1f}s", flush=True)

    if prefixes and set(snapshots) != set(prefixes):
        raise ValueError("Coordinate stream ended before every requested snapshot prefix.")
    if n_draws in snapshots:
        result = dict(snapshots[n_draws])
    else:
        result = finish_prefix(score_mean, score_m2, draw_radius_mean, n_draws)
    if snapshot_prefixes is not None:
        result["prefix_results"] = snapshots
    return result
