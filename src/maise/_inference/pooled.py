"""Fast single-scale pooled local WLS SpaVCM with first-order Total-SE.

The estimator uses first-order coordinate-score propagation:

* one common adaptive k;
* a Gaussian kernel truncated at the k-th neighbour, normalised per knot;
* a local WLS of every coefficient;
* an unweighted-RSS response variance;
* first-order score propagation of coordinate draws around the frozen
  canonical fit.

It is rewritten for large cell-level data:

* designs are nested column subsets of one pooled design matrix and share
  every neighbourhood;
* all genes are fitted together;
* each draw needs one neighbour search, shared by every gene and design;
* a draw moves the status coefficient by sum_k u_mk (y_k - x_k' beta_m), with
  u_mk = w_mk c_m' x_k and c_m the status row of H_m^{-1}. One weighted
  gather of the responses per draw therefore serves all genes;
* the Welford state stays on the compute device, and nested draw prefixes are
  snapshots of one stream.

The backend is torch on CPU or CUDA. Gathers, batched matmuls and top-k have
fixed reduction orders, so results are reproducible for a fixed device and
chunk size.
"""

from __future__ import annotations

import hashlib
import json
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch

from .statistics import _two_sided_p, satterthwaite_df
from .exact_neighbors import DrawBankBound, DrawBankDigest, ExactNeighborSearch, array_sha256


def _as_tensor(array, device, dtype) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(array), device=device, dtype=dtype)


def knn(points: torch.Tensor, targets: torch.Tensor, k: int, chunk: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact brute-force k nearest neighbours, sorted by distance."""
    distances, indices = [], []
    for start in range(0, len(targets), chunk):
        block = torch.cdist(targets[start:start + chunk], points, compute_mode="donot_use_mm_for_euclid_dist")
        value, index = torch.topk(block, k, dim=1, largest=False, sorted=True)
        distances.append(value)
        indices.append(index)
    return torch.cat(distances), torch.cat(indices)


def kernel_weights(distances: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Gaussian weights at d / d_k, normalised to sum to one per knot."""
    distances = distances.to(dtype)
    radius = distances[:, -1:]
    if not torch.isfinite(radius).all() or torch.any(radius <= 0):
        raise ValueError("A neighbourhood has a nonpositive or nonfinite k-th neighbour radius.")
    weights = torch.exp(-0.5 * (distances / radius) ** 2)
    return weights / weights.sum(dim=1, keepdim=True)


def gather_reduce(index: torch.Tensor, coefficient: torch.Tensor, features: torch.Tensor, chunk: int) -> torch.Tensor:
    """Return sum_k coefficient[m, k] * features[index[m, k]] for every knot m.

    ``coefficient`` is (M, k) or (M, S, k) for S stacked coefficient sets; the
    result is (M, D) or (M, S, D).
    """
    stacked = coefficient.dim() == 3
    out = []
    for start in range(0, len(index), chunk):
        block = features[index[start:start + chunk]]
        coef = coefficient[start:start + chunk]
        reduced = torch.bmm(coef if stacked else coef.unsqueeze(1), block)
        out.append(reduced if stacked else reduced.squeeze(1))
    return torch.cat(out)


def _outer_features(design: torch.Tensor) -> torch.Tensor:
    n, p = design.shape
    return (design[:, :, None] * design[:, None, :]).reshape(n, p * p)


def _rank_and_condition(h: torch.Tensor, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Rank of W^{1/2} X and the standardized condition number from H = X'WX.

    Weights sum to one, so the standardized design [1, (x - m) / s] has Z'WZ
    = blockdiag(1, R), where R is the weighted correlation of the non-intercept
    columns.
    """
    p = h.shape[1]
    eigen = torch.linalg.eigvalsh(h).clamp_min(0.0)
    singular = torch.sqrt(eigen)
    tolerance = torch.finfo(h.dtype).eps * max(k, p) * singular[:, -1:]
    rank = (singular > tolerance).sum(dim=1)
    mean = h[:, 0, 1:]
    covariance = h[:, 1:, 1:] - mean[:, :, None] * mean[:, None, :]
    scale = torch.sqrt(torch.diagonal(covariance, dim1=1, dim2=2).clamp_min(0.0))
    condition = torch.full((len(h),), float("inf"), dtype=h.dtype, device=h.device)
    ok = torch.all(scale > torch.finfo(h.dtype).eps, dim=1)
    if ok.any():
        correlation = covariance[ok] / (scale[ok][:, :, None] * scale[ok][:, None, :])
        values = torch.linalg.eigvalsh(correlation)
        low = torch.clamp(values[:, 0], max=1.0)
        high = torch.clamp(values[:, -1], min=1.0)
        positive = low > 0
        cond_ok = torch.full_like(low, float("inf"))
        cond_ok[positive] = torch.sqrt(high[positive] / low[positive])
        condition[ok] = cond_ok
    return rank.cpu().numpy(), condition.cpu().numpy()


def fit_pooled_single_scale(
    coords: np.ndarray,
    design: np.ndarray,
    responses: np.ndarray,
    target_index: np.ndarray,
    k: int,
    designs: Mapping[str, Sequence[int]],
    *,
    status_column: int = 1,
    status_columns: Sequence[int] | None = None,
    fixed_rows: np.ndarray | None = None,
    draws: Iterable[np.ndarray] | None = None,
    snapshots: Sequence[int] = (),
    condition_number_max: float = 1000.0,
    fixed_atol: float = 0.0,
    device: str = "cpu",
    geometry_dtype: torch.dtype = torch.float64,
    knot_chunk: int = 64,
    knn_chunk: int = 1024,
    neighbor_backend: str = "brute_force",
    neighbor_bound: DrawBankBound | None = None,
    candidate_budget_bytes: int = 64 << 20,
) -> dict:
    """Fit every design at the target rows and propagate coordinate draws.

    ``coords`` (N, 2), ``design`` (N, P) and ``responses`` (N, G) describe the
    pooled support. The targets are ``coords[target_index]`` and must be fixed
    rows. Each draw is a full (N, 2) coordinate array whose ``fixed_rows`` are
    unchanged. ``designs`` maps a name to design column indices; every design
    must contain ``status_column`` and the intercept column 0.

    Neighbours default to the unchanged torch brute-force implementation.
    ``ckdtree`` opts into exact CPU indexing (distances on the fit device).
    ``bounded`` requires a bound from ``scan_draw_bank`` over the entire draw
    stream, then a fresh, identical stream for fitting. Candidates use fixed
    targets and canonical r_k + 2D; ambiguous ordering falls back to brute
    force. The byte budget bounds candidate storage/work, not the existing
    M-by-k results or brute-force ``knn_chunk`` buffers.

    ``status_columns`` opts into several status columns per fit (for example
    several treatment contrasts). Every design must contain all of them. The
    results for ``status_column`` keep the design's name; each further status
    ``c`` is reported under ``"<design>@<c>"`` with the same fields. One
    neighbour search and one response gather per draw serve every design and
    status. Leaving it unset reproduces the single-status fit exactly.

    """
    coords = np.asarray(coords, dtype=np.float64)
    design_np = np.asarray(design, dtype=np.float64)
    responses_np = np.asarray(responses, dtype=np.float64)
    target_index = np.asarray(target_index, dtype=np.int64)
    n, p_full = design_np.shape
    if coords.shape != (n, 2) or responses_np.shape[0] != n or responses_np.ndim != 2:
        raise ValueError("coords, design and responses must share the pooled row axis.")
    if not all(np.isfinite(array).all() for array in (coords, design_np, responses_np)):
        raise ValueError("coords, design and responses must be finite.")
    if not np.allclose(design_np[:, 0], 1.0):
        raise ValueError("Design column 0 must be the intercept.")
    if not isinstance(k, (int, np.integer)) or not p_full < k <= n:
        raise ValueError(f"k must be an integer in [{p_full + 1}, {n}].")
    fixed = np.zeros(n, dtype=bool) if fixed_rows is None else np.asarray(fixed_rows, dtype=bool)
    if draws is not None and not fixed[target_index].all():
        raise ValueError("Targets must be fixed rows when coordinate draws are supplied.")
    for name, columns in designs.items():
        if columns[0] != 0 or status_column not in columns or len(set(columns)) != len(columns):
            raise ValueError(f"Design {name!r} must start with the intercept and contain the status column.")
    statuses = [int(status_column)]
    if status_columns is not None:
        requested = [int(c) for c in status_columns]
        if len(set(requested)) != len(requested) or status_column not in requested:
            raise ValueError("status_columns must be distinct and include status_column.")
        statuses += [c for c in requested if c != status_column]
        for name, columns in designs.items():
            missing = [c for c in statuses if c not in columns]
            if missing:
                raise ValueError(f"Design {name!r} lacks status columns {missing}.")
    snapshots = sorted(int(value) for value in snapshots)
    if neighbor_backend not in ("brute_force", "ckdtree", "bounded"):
        raise ValueError("neighbor_backend must be brute_force, ckdtree or bounded.")
    if neighbor_bound is not None:
        if neighbor_backend != "bounded":
            raise ValueError("neighbor_bound is only valid with neighbor_backend='bounded'.")
        if not isinstance(neighbor_bound, DrawBankBound):
            raise ValueError("Use scan_draw_bank to create a full-bank DrawBankBound.")
        neighbor_bound.validate(coords, geometry_dtype)
    if neighbor_backend == "bounded" and draws is not None and neighbor_bound is None:
        raise ValueError("Bounded draw search requires a complete scan_draw_bank bound.")

    dtype = torch.float64
    points = _as_tensor(coords, device, geometry_dtype)
    targets = points[torch.as_tensor(target_index, device=device)]
    x_full = _as_tensor(design_np, device, dtype)
    y = _as_tensor(responses_np, device, dtype)
    m, g = len(target_index), responses_np.shape[1]

    search = None
    draw_digest = None
    if neighbor_backend != "brute_force":
        search = ExactNeighborSearch(
            points, targets, int(k), knn_chunk, backend=neighbor_backend, brute_force=knn,
            max_displacement=neighbor_bound.max_displacement if neighbor_bound else 0.0,
            candidate_budget_bytes=candidate_budget_bytes,
        )
        draw_digest = DrawBankDigest(coords.shape)
    distances, index = (knn(points, targets, int(k), knn_chunk) if search is None else search.query(points))
    weights = kernel_weights(distances, dtype)
    ones = torch.ones_like(weights)
    xx = _outer_features(x_full)
    xy = (x_full[:, :, None] * y[:, None, :]).reshape(n, p_full * g)
    h_full = gather_reduce(index, weights, xx, knot_chunk).reshape(m, p_full, p_full)
    q_full = gather_reduce(index, weights ** 2, xx, knot_chunk).reshape(m, p_full, p_full)
    b_full = gather_reduce(index, weights, xy, knot_chunk).reshape(m, p_full, g)
    su_xx = gather_reduce(index, ones, xx, knot_chunk).reshape(m, p_full, p_full)
    su_xy = gather_reduce(index, ones, xy, knot_chunk).reshape(m, p_full, g)
    su_yy = gather_reduce(index, ones, y ** 2, knot_chunk)
    status_counts = gather_reduce(index, ones, x_full[:, [status_column]], knot_chunk)[:, 0]
    del xy

    point: dict[str, dict] = {}
    for name, columns in designs.items():
        cols = torch.as_tensor(list(columns), device=device)
        h = h_full[:, cols][:, :, cols]
        rank, condition = _rank_and_condition(h, int(k))
        p = len(columns)
        bad = (rank != p) | ~np.isfinite(condition) | (condition > condition_number_max)
        if bad.any():
            first = int(np.flatnonzero(bad)[0])
            raise np.linalg.LinAlgError(
                f"Design {name!r} is not estimable at knot {first}: rank={rank[first]}/{p}, "
                f"standardized condition={condition[first]:.6g} (limit {condition_number_max:.6g})."
            )
        h_inv = torch.linalg.inv(h)
        beta = h_inv @ b_full[:, cols]
        sxx = su_xx[:, cols][:, :, cols]
        sxy = su_xy[:, cols]
        rss = su_yy - 2.0 * (beta * sxy).sum(dim=1) + torch.einsum("mpg,mpq,mqg->mg", beta, sxx, beta)
        rss = rss.clamp_min(0.0)
        df = float(k) - torch.as_tensor(rank, device=device, dtype=dtype)
        sigma2 = rss / df[:, None]
        sandwich = h_inv @ q_full[:, cols][:, :, cols] @ h_inv
        for status in statuses:
            s = list(columns).index(status)
            variance_factor = sandwich[:, s, s]
            response_variance = sigma2 * variance_factor[:, None]
            point[name if status == status_column else f"{name}@{status}"] = {
                "columns": list(columns), "status_column": status, "status_position": s, "cols": cols,
                "beta": beta, "c_status": h_inv[:, s, :].contiguous(),
                "beta_status": beta[:, s, :].contiguous(), "df": df,
                "response_variance": response_variance, "rss": rss, "sigma2": sigma2,
                "variance_factor": variance_factor, "rank": rank, "condition": condition,
            }

    names = list(point)
    welford = {name: {"mean": torch.zeros((m, g), dtype=dtype, device=device),
                      "m2": torch.zeros((m, g), dtype=dtype, device=device)} for name in names}
    snapshot_state: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    n_draws = 0
    fixed_t = torch.as_tensor(fixed, device=device)
    reference_points = points[fixed_t]
    if draws is not None:
        for draw in draws:
            draw_np = np.asarray(draw, dtype=np.float64)
            if draw_digest is not None:
                draw_np = draw_digest.update(draw_np)
            draw_t = _as_tensor(draw_np, device, geometry_dtype)
            if draw_t.shape != (n, 2) or not torch.isfinite(draw_t).all():
                raise ValueError("Every coordinate draw must be a finite (N, 2) array.")
            if torch.max(torch.abs(draw_t[fixed_t] - reference_points)) > fixed_atol:
                raise ValueError("Fixed rows moved in a coordinate draw.")
            draw_distances, draw_index = (knn(draw_t, targets, int(k), knn_chunk) if search is None
                                          else search.query(draw_t, is_draw=True))
            draw_weights = kernel_weights(draw_distances, dtype)
            shifts = _draw_status_shift(draw_index, draw_weights, x_full, y, point, names, knot_chunk)
            n_draws += 1
            for name in names:
                beta_draw = point[name]["beta_status"] + shifts[name]
                state = welford[name]
                delta = beta_draw - state["mean"]
                state["mean"] += delta / n_draws
                state["m2"] += delta * (beta_draw - state["mean"])
            if n_draws in snapshots:
                snapshot_state[n_draws] = {name: (welford[name]["mean"].cpu().numpy().copy(),
                                                  welford[name]["m2"].cpu().numpy().copy()) for name in names}
    if draws is not None and n_draws < 2:
        raise ValueError("At least two coordinate draws are required.")
    if neighbor_bound is not None:
        neighbor_bound.verify_stream(draw_digest)
    missing = [value for value in snapshots if value not in snapshot_state]
    if missing:
        raise ValueError(f"Snapshot prefixes {missing} exceed the {n_draws} draws supplied.")

    results = {}
    for name in names:
        fit = point[name]
        beta_status = fit["beta_status"].cpu().numpy()
        response_variance = fit["response_variance"].cpu().numpy()
        df = fit["df"].cpu().numpy()
        t_response, p_response = _two_sided_p(beta_status, response_variance, df)
        result = {
            "columns": fit["columns"], "status_column": fit["status_column"], "beta_status": beta_status,
            "beta": fit["beta"].cpu().numpy(), "response_variance": response_variance,
            "response_se": np.sqrt(response_variance), "df": df,
            "t_response": t_response, "p_response": p_response,
            "rss": fit["rss"].cpu().numpy(), "sigma2": fit["sigma2"].cpu().numpy(),
            "variance_factor": fit["variance_factor"].cpu().numpy(),
            "rank": fit["rank"], "standardized_condition_number": fit["condition"],
        }
        if draws is not None:
            prefixes = {**snapshot_state, n_draws: {name: (welford[name]["mean"].cpu().numpy(),
                                                            welford[name]["m2"].cpu().numpy())}}
            by_prefix = {}
            for prefix, state in sorted(prefixes.items()):
                mean, m2 = state[name]
                alignment_variance = np.maximum(m2 / (prefix - 1), 0.0)
                total_variance = response_variance + alignment_variance
                total_df = satterthwaite_df(response_variance, alignment_variance, df[:, None], int(prefix))
                t_total, p_total = _two_sided_p(beta_status, total_variance, total_df)
                by_prefix[prefix] = {
                    "alignment_variance": alignment_variance, "alignment_se": np.sqrt(alignment_variance),
                    "alignment_mean_shift": mean - beta_status, "total_variance": total_variance,
                    "total_se": np.sqrt(total_variance), "total_df": total_df,
                    "t_total": t_total, "p_total": p_total,
                }
            result["prefixes"] = by_prefix
            result.update(by_prefix[n_draws])
        results[name] = result
    radius = distances[:, -1].cpu().numpy()
    counts = status_counts.cpu().numpy()
    output = {
        "results": results,
        "qc": {"n_rows": n, "n_targets": m, "n_genes": g, "k": int(k), "n_draws": n_draws,
               "canonical_radius": radius, "status_sum": counts,
               "weight_sum_max_abs_error": float(torch.max(torch.abs(weights.sum(dim=1) - 1)).cpu()),
               "device": str(device), "geometry_dtype": str(geometry_dtype)},
        "neighbors": index.cpu().numpy(),
    }
    if search is not None:
        output["qc"]["neighbor_search"] = search.qc
        inputs = {"coords": array_sha256(np.asarray(coords, dtype="<f8")),
                  "design": array_sha256(np.asarray(design_np, dtype="<f8")),
                  "responses": array_sha256(np.asarray(responses_np, dtype="<f8")),
                  "target_index": array_sha256(np.asarray(target_index, dtype="<i8")),
                  "fixed_rows": array_sha256(fixed.astype(np.uint8))}
        inference = {"designs": {str(name): [int(c) for c in columns] for name, columns in designs.items()},
                     "k": int(k), "status_column": int(status_column), "fixed_atol": fixed_atol,
                     "condition_number_max": condition_number_max, "geometry_dtype": str(geometry_dtype),
                     "snapshots": snapshots}
        if status_columns is not None:
            inference["status_columns"] = statuses
        output["qc"]["input_provenance"] = {
            "schema": "pooled-exact-neighbor-inputs-v1", "array_sha256": inputs,
            "inference": inference,
            "inference_sha256": hashlib.sha256(json.dumps(inference, sort_keys=True).encode()).hexdigest(),
            "draw_bank_sha256": draw_digest.hexdigest(), "draw_count": draw_digest.count,
            "bound": neighbor_bound.manifest() if neighbor_bound else None,
            "complete_draw_stream_verified": neighbor_bound is not None,
            "checkpoint_resume": False, "draw_shards": False,
            "execution": {"neighbor_backend": neighbor_backend, "device": str(device),
                          "knot_chunk": knot_chunk, "knn_chunk": knn_chunk,
                          "candidate_budget_bytes": candidate_budget_bytes,
                          "torch": str(torch.__version__), "numpy": np.__version__},
        }
    return output


def _draw_status_shift(index, weights, x_full, y, point, names, chunk) -> dict[str, torch.Tensor]:
    """First-order status-coefficient shift for every design, sharing one response gather."""
    m = len(index)
    shifts = {name: [] for name in names}
    for start in range(0, m, chunk):
        stop = min(start + chunk, m)
        idx = index[start:stop]
        w = weights[start:stop]
        x_local = x_full[idx]                     # (mc, k, P)
        u = []
        for name in names:
            fit = point[name]
            xc = torch.einsum("mkp,mp->mk", x_local[:, :, fit["cols"]], fit["c_status"][start:stop])
            u.append(w * xc)
        u = torch.stack(u, dim=1)                 # (mc, S, k)
        dy = torch.bmm(u, y[idx])                 # (mc, S, G)
        dx = torch.bmm(u, x_local)                # (mc, S, P)
        for position, name in enumerate(names):
            fit = point[name]
            beta = fit["beta"][start:stop]        # (mc, p, G)
            dx_design = dx[:, position][:, fit["cols"]]
            shifts[name].append(dy[:, position] - torch.einsum("mp,mpg->mg", dx_design, beta))
    return {name: torch.cat(parts) for name, parts in shifts.items()}


__all__ = ["fit_pooled_single_scale", "gather_reduce", "kernel_weights", "knn"]
