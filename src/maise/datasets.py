"""Small, reproducible spatial transcriptomics examples."""
from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix


def synthetic_pair(n_side=20, n_genes=80, *, seed=42, overlap=0.85, effect_size=0.6):
    """Generate reference and query count matrices with known spatial structure.

    Each slice contains ``n_side ** 2`` observations on a two-dimensional grid.
    The query has a smooth deformation, a rotation and translation, and a local
    expression effect in the first five genes. ``overlap`` controls the fraction
    of the reference horizontal extent shared by the query. The observations
    include ``sample`` and ``batch_covariate`` columns; genes include an
    ``is_effect`` truth flag. Known query positions in the reference frame are
    stored in ``query.obsm['spatial_truth']`` for tutorial visualization.

    Returns
    -------
    reference, query : anndata.AnnData
        Independent count matrices in ``X`` and ``layers['counts']`` with
        coordinates in ``obsm['spatial']``. No network access is required.
    """
    if isinstance(n_side, bool) or not isinstance(n_side, (int, np.integer)) or n_side < 6:
        raise ValueError("n_side must be an integer >= 6.")
    if isinstance(n_genes, bool) or not isinstance(n_genes, (int, np.integer)) or n_genes < 12:
        raise ValueError("n_genes must be an integer >= 12.")
    if not np.isfinite(overlap) or not 0.5 <= overlap <= 1:
        raise ValueError("overlap must be between 0.5 and 1.")
    if not np.isfinite(effect_size):
        raise ValueError("effect_size must be finite.")
    rng = np.random.default_rng(seed)
    axis = np.linspace(0, 1, n_side)
    xx, yy = np.meshgrid(axis, axis)
    ref_xy = np.column_stack([xx.ravel(), yy.ravel()])
    query_truth = ref_xy.copy()
    query_truth[:, 0] += 1 - overlap
    n = len(ref_xy)
    centers = rng.uniform(-0.1, 1.1, size=(n_genes, 2))
    widths = rng.uniform(0.1, 0.3, n_genes)
    amplitudes = rng.uniform(1.8, 3.4, n_genes)
    baseline = rng.uniform(0.4, 1.2, n_genes)

    def intensity(xy):
        dist2 = ((xy[:, None] - centers[None]) ** 2).sum(axis=-1)
        return np.exp(baseline[None] + amplitudes[None] * np.exp(-dist2 / (2 * widths[None] ** 2)))

    ref_mean, query_mean = intensity(ref_xy), intensity(query_truth)
    region = (query_truth[:, 0] > 0.4) & (query_truth[:, 0] < 0.8) & (query_truth[:, 1] > 0.4)
    query_mean[region, :5] *= np.exp(effect_size)
    theta = 0.12
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    query_xy = query_truth.copy()
    query_xy[:, 0] += 0.025 * np.sin(2 * np.pi * query_truth[:, 1])
    query_xy = query_xy @ rotation.T + np.array([0.08, -0.04])
    genes = pd.Index([f"Gene{i:03d}" for i in range(n_genes)])
    var = pd.DataFrame({"is_effect": np.arange(n_genes) < 5}, index=genes)

    def make(mean, xy, sample):
        counts = csr_matrix(rng.poisson(mean).astype(np.int32))
        obs = pd.DataFrame({"sample": sample, "batch_covariate": rng.normal(size=n)}, index=[f"{sample}_{i:04d}" for i in range(n)])
        result = AnnData(counts, obs=obs, var=var.copy())
        result.layers["counts"] = counts.copy()
        result.obsm["spatial"] = xy.copy()
        result.uns["synthetic"] = {"seed": int(seed), "overlap": float(overlap), "effect_size": float(effect_size)}
        return result

    reference = make(ref_mean, ref_xy, "reference")
    query = make(query_mean, query_xy, "query")
    query.obsm["spatial_truth"] = query_truth
    query.obs["effect_region"] = region
    return reference, query
