"""Spatially varying condition effects with explicit inference backends.

Both backends fit a query-minus-reference contrast on mapped common support.
Effects and standard errors are reported in log1p(CP10k) expression units.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import sparse, stats

from ._inference.statistics import acat_combine_pvalues, benjamini_hochberg

__all__ = ["InferenceResult", "fit"]


@dataclass
class InferenceResult:
    """Local effect estimates, gene-level tests and reproducible fit metadata.

    ``estimates`` contains one row per reference knot and requested gene.
    ``gene_summary`` combines valid local P values with ACAT and applies BH
    across the complete requested gene family. Failed genes remain in that
    family with P=Q=1 (their local estimates retain explicit failure status).
    """

    estimates: pd.DataFrame
    gene_summary: pd.DataFrame
    metadata: dict[str, Any]

    def to_state(self) -> dict[str, Any]:
        return {"kind": "inference", "schema_version": 1,
                "estimates": self.estimates.copy(),
                "gene_summary": self.gene_summary.copy(),
                "metadata": dict(self.metadata)}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "InferenceResult":
        if state.get("kind") != "inference" or state.get("schema_version") != 1:
            raise ValueError("Unsupported inference result schema.")
        estimates = pd.DataFrame(state["estimates"]).copy()
        summary = pd.DataFrame(state["gene_summary"]).copy()
        required = {"knot_id", "gene", "x", "y", "effect", "response_se",
                    "alignment_se", "total_se", "df", "t", "p", "status"}
        if not required.issubset(estimates.columns):
            raise ValueError("Inference result is missing estimate columns.")
        if not {"gene", "p", "q", "status"}.issubset(summary.columns):
            raise ValueError("Inference result is missing gene-summary columns.")
        return cls(estimates, summary, dict(state["metadata"]))

    def save(self, path):
        """Save this result through :func:`maise.io.save`."""
        from .io import save
        return save(self, path)


def _ids(values, label: str) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 1 or len(values) == 0 or pd.isna(values).any():
        raise ValueError(f"{label} must be nonempty, unique, nonmissing identifiers.")
    values = values.astype(str)
    if len(np.unique(values)) != len(values):
        raise ValueError(f"{label} must be unique.")
    return values


def _positive_integer(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _coordinates(values, n, name):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (n, 2) or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite coordinates with shape ({n}, 2).")
    return values


def _mask(values, n, name):
    values = np.asarray(values)
    if values.shape != (n,) or values.dtype.kind != "b":
        raise ValueError(f"{name} must be a boolean vector of length {n}.")
    if not values.any():
        raise ValueError(f"{name} selects no supported observations.")
    return values


def _log_counts(adata, indices, mask, counts_layer, label):
    if counts_layer is None:
        counts = adata.X
    else:
        if counts_layer not in adata.layers:
            raise ValueError(f"{label} has no counts layer {counts_layer!r}; use counts_layer=None for X.")
        counts = adata.layers[counts_layer]
    if counts.shape != (len(adata.obs_names), len(adata.var_names)):
        raise ValueError(f"{label} counts shape does not match its observation and gene axes.")
    values = counts.data if sparse.issparse(counts) else np.asarray(counts)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{label} counts must be finite and nonnegative.")
    library = np.asarray(counts.sum(axis=1), dtype=float).reshape(-1)[mask]
    if not np.isfinite(library).all() or np.any(library <= 0):
        raise ValueError(f"{label} supported observations must have positive library sizes.")
    selected = counts[mask][:, indices]
    if sparse.issparse(selected):
        selected = selected.toarray()
    return np.log1p(np.asarray(selected, dtype=float) * (1e4 / library[:, None]))


def _prepare(reference, query, mapping, genes, covariates, counts_layer, uncertainty, target_indices):
    ref_ids = _ids(reference.obs_names, "reference observation IDs")
    qry_ids = _ids(query.obs_names, "query observation IDs")
    for values, expected, name in [(mapping.reference_ids, ref_ids, "reference"),
                                   (mapping.query_ids, qry_ids, "query")]:
        if not np.array_equal(_ids(values, f"mapping {name} IDs"), expected):
            raise ValueError(f"mapping {name} IDs must exactly match AnnData observation order.")
    ref_coords = _coordinates(mapping.reference_coordinates, len(ref_ids), "reference_coordinates")
    qry_coords = _coordinates(mapping.query_coordinates, len(qry_ids), "query_coordinates")
    ref_mask = _mask(mapping.reference_mask, len(ref_ids), "reference_mask")
    qry_mask = _mask(mapping.query_mask, len(qry_ids), "query_mask")
    ref_genes = _ids(reference.var_names, "reference gene IDs")
    qry_genes = _ids(query.var_names, "query gene IDs")
    if isinstance(genes, str):
        genes = [genes]
    genes = _ids(ref_genes[np.isin(ref_genes, qry_genes)] if genes is None else genes, "genes")
    ri, qi = pd.Index(ref_genes).get_indexer(genes), pd.Index(qry_genes).get_indexer(genes)
    if np.any(ri < 0) or np.any(qi < 0):
        raise ValueError("All requested genes must occur in both input AnnData objects.")
    expression = np.vstack([_log_counts(reference, ri, ref_mask, counts_layer, "reference"),
                            _log_counts(query, qi, qry_mask, counts_layer, "query")])
    mean, scale = expression.mean(axis=0), expression.std(axis=0)
    variable = np.isfinite(scale) & (scale > 1e-12)
    y = np.zeros_like(expression)
    y[:, variable] = (expression[:, variable] - mean[variable]) / scale[variable]
    n_ref = int(ref_mask.sum())
    coords = np.vstack([ref_coords[ref_mask], qry_coords[qry_mask]])
    fixed = np.arange(len(coords)) < n_ref
    design_columns = [np.ones(len(coords)), np.where(fixed, -0.5, 0.5)]
    if isinstance(covariates, str):
        covariates = (covariates,)
    covariates = tuple(covariates)
    if len(set(covariates)) != len(covariates):
        raise ValueError("covariates must be unique column names.")
    covariate_scaling = {}
    for name in covariates:
        if name not in reference.obs or name not in query.obs:
            raise ValueError(f"Covariate {name!r} must occur in both .obs tables.")
        try:
            values = np.concatenate([np.asarray(reference.obs[name], float)[ref_mask],
                                     np.asarray(query.obs[name], float)[qry_mask]])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Covariate {name!r} must be numeric; encode categories explicitly.") from exc
        if not np.isfinite(values).all() or values.std() <= 1e-12:
            raise ValueError(f"Covariate {name!r} must be finite and nonconstant on support.")
        covariate_scaling[name] = {"mean": float(values.mean()), "std": float(values.std())}
        design_columns.append((values - values.mean()) / values.std())
    design = np.column_stack(design_columns)
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("The pooled design matrix is rank deficient; check condition and covariates.")
    retained_ref = np.flatnonzero(ref_mask)
    if target_indices is None:
        targets = np.arange(n_ref)
    else:
        raw = np.asarray(target_indices)
        if (raw.ndim != 1 or not len(raw) or raw.dtype.kind not in "iu"
                or len(np.unique(raw)) != len(raw) or not np.isin(raw, retained_ref).all()):
            raise ValueError("target_indices must be unique supported original reference row indices.")
        targets = pd.Index(retained_ref).get_indexer(raw)
    draws = None
    if uncertainty == "total":
        if mapping.coordinate_draws is None:
            raise ValueError("uncertainty='total' requires mapping.coordinate_draws; generate mapping UQ first.")
        draws = np.asarray(mapping.coordinate_draws, dtype=np.float64)
        if draws.ndim != 3 or draws.shape[1:] != (len(qry_ids), 2) or len(draws) < 2 or not np.isfinite(draws).all():
            raise ValueError("coordinate_draws must be finite B x N_query x 2 with B >= 2.")
    def draw_stream() -> Iterable[np.ndarray]:
        for draw in draws:
            yield np.vstack([ref_coords[ref_mask], draw[qry_mask]])
    return dict(coords=coords, design=design, y=y, genes=genes, scale=scale, mean=mean,
                variable=variable, targets=targets, fixed=fixed, draws=draws,
                draw_stream=draw_stream, knot_ids=ref_ids[ref_mask][targets],
                n_ref=n_ref, n_query=int(qry_mask.sum()), covariates=covariates,
                covariate_scaling=covariate_scaling)


def fit(reference, query, *, mapping, backend: str, genes=None, covariates=(),
        counts_layer: str | None = "counts", k: int | None = None, bw_candidates=None,
        uncertainty: str = "total", device: str = "cpu", **backend_options) -> InferenceResult:
    """Estimate spatial query-minus-reference expression effects.

    Parameters
    ----------
    reference, query : anndata.AnnData
        Count matrices with unique gene and observation names.
    mapping : maise.map.MappingResult
        Matching IDs, canonical coordinates, support masks and optional joint
        coordinate draws. The input objects must retain the mapping ID order.
    backend : {'pooled', 'mgwr'}
        Required: single-scale pooled WLS or coefficient-specific adaptive MGWR.
    genes : sequence of str, optional
        Shared genes, in the requested order. Defaults to all shared genes.
        Normalization always uses the complete library before selecting genes.
    covariates : sequence of str
        Numeric .obs columns included after the intercept and condition term.
    counts_layer : str or None
        Raw-count layer; None explicitly selects .X.
    k : int, optional
        Pooled neighborhood size; defaults to min(480, N_support - 1).
    bw_candidates : sequence of int, optional
        MGWR adaptive neighbor-count candidates. Selection uses AICc.
    uncertainty : {'total', 'response'}
        Total propagates joint coordinate draws. Response fits without UQ and
        leaves alignment_se/total_se as NaN to distinguish uncomputed fields.
    device : str
        Torch CPU/CUDA device for pooled WLS. MGWR requires 'cpu'.
    **backend_options
        Shared: target_indices (original reference rows), condition_number_max.
        Pooled: knot_chunk, knn_chunk, neighbor_backend ('brute_force' or 'ckdtree').
        MGWR: max_iter, tol, fixed_bws (one per coefficient), target_chunk_size.

    Returns
    -------
    InferenceResult
        Local estimates in log1p(CP10k) units and full-family ACAT/BH summaries.
    """
    if backend not in {"pooled", "mgwr"}:
        raise ValueError("backend must be explicitly 'pooled' or 'mgwr'.")
    if uncertainty not in {"total", "response"}:
        raise ValueError("uncertainty must be 'total' or 'response'.")
    allowed = {"target_indices", "condition_number_max"}
    allowed |= {"knot_chunk", "knn_chunk", "neighbor_backend"} if backend == "pooled" else {
        "max_iter", "tol", "fixed_bws", "target_chunk_size"}
    unknown = set(backend_options) - allowed
    if unknown:
        raise TypeError(f"Unsupported {backend} options: {', '.join(sorted(unknown))}")
    if backend == "pooled" and bw_candidates is not None:
        raise ValueError("bw_candidates applies only to backend='mgwr'.")
    if backend == "mgwr" and k is not None:
        raise ValueError("k applies only to backend='pooled'; use bw_candidates or fixed_bws for MGWR.")
    if backend == "mgwr" and device != "cpu":
        raise ValueError("The MGWR backend supports device='cpu' only.")
    target_indices = backend_options.pop("target_indices", None)
    data = _prepare(reference, query, mapping, genes, covariates, counts_layer, uncertainty, target_indices)
    coords, design, y = data["coords"], data["design"], data["y"]
    targets, genes = data["targets"], data["genes"]
    m, g = len(targets), len(genes)
    arrays = {name: np.full((m, g), np.nan) for name in (
        "effect", "response_se", "alignment_se", "total_se", "df", "t", "p")}
    statuses = np.full((m, g), "constant_expression", dtype=object)
    variable_indices = np.flatnonzero(data["variable"])
    condition = float(backend_options.pop("condition_number_max", 1000.0 if backend == "pooled" else 1e12))
    if not np.isfinite(condition) or condition <= 1:
        raise ValueError("condition_number_max must be finite and greater than 1.")
    settings = {"condition_number_max": condition}
    failures = {}
    bandwidths = {}
    if backend == "pooled":
        k = min(480, len(coords) - 1) if k is None else _positive_integer(k, "k")
        if not design.shape[1] < k <= len(coords):
            raise ValueError("k must exceed the number of coefficients and not exceed supported observations.")
        options = {"knot_chunk": 64, "knn_chunk": 1024, "neighbor_backend": "brute_force", **backend_options}
        for name in ("knot_chunk", "knn_chunk"):
            options[name] = _positive_integer(options[name], name)
        if options["neighbor_backend"] not in {"brute_force", "ckdtree"}:
            raise ValueError("neighbor_backend must be 'brute_force' or 'ckdtree'.")
        settings.update(k=k, **options)
        if len(variable_indices):
            from ._inference.pooled import fit_pooled_single_scale
            fitted = fit_pooled_single_scale(coords, design, y[:, variable_indices], targets, k,
                {"condition": tuple(range(design.shape[1]))}, fixed_rows=data["fixed"],
                draws=data["draw_stream"]() if data["draws"] is not None else None,
                device=device, condition_number_max=condition, **options)
            result = fitted["results"]["condition"]
            arrays["effect"][:, variable_indices] = result["beta_status"]
            arrays["response_se"][:, variable_indices] = result["response_se"]
            suffix = "total" if uncertainty == "total" else "response"
            arrays["df"][:, variable_indices] = result["total_df"] if uncertainty == "total" else result["df"][:, None]
            for name in ("t", "p"):
                arrays[name][:, variable_indices] = result[f"{name}_{suffix}"]
            if uncertainty == "total":
                for name in ("alignment_se", "total_se"):
                    arrays[name][:, variable_indices] = result[name]
            statuses[:, variable_indices] = "ok"
    else:
        from ._inference.mgwr import mgwr_fit, mgwr_selection_conditioned_alignment_uq
        options = {"max_iter": 50, "tol": 1e-5, "target_chunk_size": 256, **backend_options}
        for name in ("max_iter", "target_chunk_size"):
            options[name] = _positive_integer(options[name], name)
        if not np.isfinite(options["tol"]) or options["tol"] <= 0:
            raise ValueError("tol must be finite and positive.")
        if bw_candidates is not None:
            bw_candidates = list(bw_candidates)
            if not bw_candidates or any(_positive_integer(v, "bw_candidates entry") > len(coords) for v in bw_candidates):
                raise ValueError("bw_candidates must be nonempty neighbor counts no larger than support.")
        fixed_bws = options.get("fixed_bws")
        if fixed_bws is not None:
            fixed_bws = list(fixed_bws)
            if len(fixed_bws) != design.shape[1] or any(
                    v is not None and _positive_integer(v, "fixed_bws entry") > len(coords) for v in fixed_bws):
                raise ValueError("fixed_bws needs one valid neighbor count or None per coefficient.")
            options["fixed_bws"] = fixed_bws
        settings.update(bw_candidates=bw_candidates, **options)
        chunk = options.pop("target_chunk_size")
        for j in variable_indices:
            try:
                fitted = mgwr_fit(coords, design, y[:, j], fit_idx=targets,
                                  bw_candidates=bw_candidates, show_progress=False, **options)
                bandwidths[str(genes[j])] = fitted["bws"].tolist()
                if not np.array_equal(fitted["fit_idx"], targets):
                    raise RuntimeError("MGWR changed the requested reference knot order.")
                if not fitted["converged"] or not np.isfinite(fitted["df"]) or fitted["df"] <= 0:
                    raise ValueError("MGWR did not converge to a fit with positive residual degrees of freedom.")
                # Every selected neighborhood must contain both conditions.
                from scipy.spatial import cKDTree
                tree = cKDTree(coords)
                for bw in np.unique(fitted["bws"]):
                    neighbors = tree.query(coords[targets], k=int(bw))[1]
                    if neighbors.ndim == 1:
                        neighbors = neighbors[:, None]
                    local = data["fixed"][neighbors]
                    if np.any(local.all(axis=1) | (~local).all(axis=1)):
                        raise ValueError("A selected MGWR neighborhood lacks one condition.")
                effect = fitted["betas_knot"][:, 1]
                response_se = fitted["se_beta"][targets, 1]
                if uncertainty == "total":
                    uq = mgwr_selection_conditioned_alignment_uq(coords, design, y[:, j], fitted,
                        data["draw_stream"](), fixed_coord_mask=data["fixed"],
                        fixed_coord_atol=0.0, condition_number_max=condition, target_chunk_size=chunk)
                    arrays["alignment_se"][:, j] = uq["alignment_se_knot"][:, 1]
                    arrays["total_se"][:, j] = uq["total_se_knot"][:, 1]
                    t, p = uq["t_total_knot"][:, 1], uq["p_total_knot"][:, 1]
                else:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        t = effect / response_se
                    p = 2 * stats.t.sf(np.abs(t), fitted["df"])
                arrays["effect"][:, j], arrays["response_se"][:, j] = effect, response_se
                arrays["df"][:, j] = fitted["df"]
                arrays["t"][:, j], arrays["p"][:, j] = t, p
                statuses[:, j] = "ok"
            except (np.linalg.LinAlgError, ValueError, RuntimeError) as exc:
                statuses[:, j] = "fit_failed"
                failures[str(genes[j])] = str(exc)
    # Return the contrast on the original normalized-expression scale.
    for name in ("effect", "response_se", "alignment_se", "total_se"):
        arrays[name] *= data["scale"][None, :]
    valid = np.ones((m, g), dtype=bool)
    for name in ("effect", "response_se", "df", "t", "p"):
        valid &= np.isfinite(arrays[name])
    valid &= (arrays["response_se"] > 0) & (arrays["df"] > 0) & (arrays["p"] >= 0) & (arrays["p"] <= 1)
    if uncertainty == "total":
        valid &= np.isfinite(arrays["alignment_se"]) & np.isfinite(arrays["total_se"])
        valid &= arrays["total_se"] >= arrays["response_se"]
    statuses[(statuses == "ok") & ~valid] = "not_estimable"
    table = {"knot_id": np.repeat(data["knot_ids"], g), "gene": np.tile(genes, m),
             "x": np.repeat(coords[targets, 0], g), "y": np.repeat(coords[targets, 1], g)}
    table.update({name: values.ravel() for name, values in arrays.items()})
    table["status"] = statuses.ravel()
    summaries = []
    for j, gene in enumerate(genes):
        ok = bool(np.all(statuses[:, j] == "ok"))
        status = "ok" if ok else str(statuses[np.flatnonzero(statuses[:, j] != "ok")[0], j])
        p = acat_combine_pvalues(arrays["p"][:, j])[0] if ok else 1.0
        summaries.append({"gene": str(gene), "p": p, "status": status,
                          "n_knots": m, "n_valid_knots": int(np.sum(statuses[:, j] == "ok"))})
    summary = pd.DataFrame(summaries)
    summary["q"] = benjamini_hochberg(summary.p.to_numpy())
    summary = summary[["gene", "p", "q", "status", "n_knots", "n_valid_knots"]]
    metadata = {"backend": backend, "uncertainty": uncertainty, "device": device,
                "contrast": "query-reference", "expression_scale": "log1p_cp10k",
                "fit_scale": "pooled_zscore_log1p_cp10k", "normalization_target": 1e4,
                "counts_layer": counts_layer, "gene_ids": genes.tolist(),
                "expression_mean": data["mean"].tolist(), "expression_std": data["scale"].tolist(),
                "n_reference_support": data["n_ref"], "n_query_support": data["n_query"],
                "n_knots": m, "n_draws": 0 if data["draws"] is None else len(data["draws"]),
                "design_columns": ["intercept", "condition", *data["covariates"]],
                "covariate_scaling": data["covariate_scaling"], "settings": settings,
                "bandwidths": bandwidths, "failures": failures,
                "df_method": "satterthwaite" if backend == "pooled" and uncertainty == "total" else "residual",
                "gene_test": "ACAT", "multiple_testing": "BH", "missing_knots": "gene_p_one"}
    return InferenceResult(pd.DataFrame(table), summary, metadata)
