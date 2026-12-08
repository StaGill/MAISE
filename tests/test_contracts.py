"""Independent checks of the public data and uncertainty contracts."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from maise import infer


@pytest.fixture
def paired_inputs():
    rng = np.random.default_rng(211)
    n = 40
    reference_xy = rng.uniform(size=(n, 2))
    query_xy = rng.uniform(size=(n, 2))
    reference_counts = rng.poisson([18, 27, 41, 2400], size=(n, 4))
    query_counts = rng.poisson([25, 31, 39, 4300], size=(n, 4))

    def adata(counts, xy, prefix, background):
        data = AnnData(
            sparse.csr_matrix(counts),
            obs=pd.DataFrame(
                {"nuisance": rng.normal(size=n)},
                index=[f"{prefix}_{i}" for i in range(n)],
            ),
            var=pd.DataFrame(index=["gene_a", "gene_b", "gene_c", background]),
        )
        data.layers["counts"] = data.X.copy()
        data.obsm["spatial"] = xy.copy()
        return data

    reference = adata(reference_counts, reference_xy, "ref", "reference_only")
    query = adata(query_counts, query_xy, "query", "query_only")
    mapping = SimpleNamespace(
        reference_ids=reference.obs_names.to_numpy(),
        query_ids=query.obs_names.to_numpy(),
        reference_coordinates=reference_xy.copy(),
        query_coordinates=query_xy.copy(),
        reference_mask=np.ones(n, dtype=bool),
        query_mask=np.ones(n, dtype=bool),
        coordinate_draws=np.repeat(query_xy[None], 3, axis=0),
    )
    return reference, query, mapping


def test_pooled_matches_direct_full_library_weighted_regression(paired_inputs):
    """The gene contrast uses all library genes, including unshared genes."""
    reference, query, mapping = paired_inputs
    targets = [2, 17]
    result = infer.fit(
        reference, query, mapping=mapping, backend="pooled", genes=["gene_a"],
        covariates=["nuisance"], uncertainty="response", k=80,
        target_indices=targets,
    )
    assert result.estimates.status.eq("ok").all()
    expression = []
    for data in (reference, query):
        counts = data.layers["counts"].toarray()
        expression.append(np.log1p(counts[:, 0] * 1e4 / counts.sum(axis=1)))
    y = np.concatenate(expression)
    nuisance = np.concatenate([reference.obs.nuisance, query.obs.nuisance])
    nuisance = (nuisance - nuisance.mean()) / nuisance.std()
    x = np.column_stack([np.ones(80), np.repeat([-.5, .5], 40), nuisance])
    coords = np.vstack([mapping.reference_coordinates, mapping.query_coordinates])
    for row, target in zip(result.estimates.itertuples(), targets):
        distance = np.linalg.norm(coords - coords[target], axis=1)
        weight = np.exp(-.5 * (distance / distance.max()) ** 2)
        weight /= weight.sum()
        h_inverse = np.linalg.inv(x.T @ (weight[:, None] * x))
        beta = h_inverse @ (x.T @ (weight * y))
        residual_variance = np.sum((y - x @ beta) ** 2) / (len(y) - x.shape[1])
        covariance = h_inverse @ (x.T @ ((weight**2)[:, None] * x)) @ h_inverse
        np.testing.assert_allclose(row.effect, beta[1], rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(row.response_se, np.sqrt(residual_variance * covariance[1, 1]), rtol=1e-9)


def test_gene_reordering_and_subsetting_do_not_change_library_normalization(paired_inputs):
    reference, query, mapping = paired_inputs
    common = dict(mapping=mapping, backend="pooled", uncertainty="response", k=60, target_indices=[1, 8])
    full = infer.fit(reference, query, **common).estimates
    subset = infer.fit(reference, query[:, ::-1].copy(), genes=["gene_b"], **common).estimates
    selected = full.loc[full.gene == "gene_b"].reset_index(drop=True)
    columns = ["effect", "response_se", "df", "t", "p"]
    np.testing.assert_allclose(selected[columns], subset[columns], rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("backend", ["pooled", "mgwr"])
def test_requested_target_order_keeps_estimates_attached_to_their_knots(paired_inputs, backend):
    reference, query, mapping = paired_inputs
    ordered = [0, 2, 4, 7, 9, 12, 15, 18, 21, 25, 31, 37]
    permuted = ordered[::2][::-1] + ordered[1::2]
    options = {"k": 70} if backend == "pooled" else {"bw_candidates": [70], "fixed_bws": [70, 70], "max_iter": 100}
    args = dict(mapping=mapping, backend=backend, genes=["gene_a"], uncertainty="total", **options)
    first = infer.fit(reference, query, target_indices=ordered, **args).estimates
    second = infer.fit(reference, query, target_indices=permuted, **args).estimates
    assert first.status.eq("ok").all()
    assert second.status.eq("ok").all()
    cols = ["x", "y", "effect", "response_se", "alignment_se", "total_se", "df", "t", "p"]
    np.testing.assert_allclose(first.set_index("knot_id").sort_index()[cols],
                               second.set_index("knot_id").sort_index()[cols], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("backend", ["pooled", "mgwr"])
def test_zero_displacement_draws_reduce_to_response_uncertainty(paired_inputs, backend):
    reference, query, mapping = paired_inputs
    options = {"k": 70} if backend == "pooled" else {"bw_candidates": [70], "fixed_bws": [70, 70], "max_iter": 100}
    result = infer.fit(reference, query, mapping=mapping, backend=backend, genes=["gene_a"],
                       uncertainty="total", target_indices=list(range(0, 40, 3)), **options)
    assert result.estimates.status.eq("ok").all()
    np.testing.assert_allclose(result.estimates.alignment_se, 0, atol=1e-14)
    np.testing.assert_allclose(result.estimates.total_se, result.estimates.response_se, rtol=1e-12)


def test_missing_draws_are_distinct_from_zero_uncertainty(paired_inputs):
    reference, query, mapping = paired_inputs
    mapping.coordinate_draws = None
    with pytest.raises(ValueError, match="coordinate_draws"):
        infer.fit(reference, query, mapping=mapping, backend="pooled", uncertainty="total")
    result = infer.fit(reference, query, mapping=mapping, backend="pooled", uncertainty="response", k=70)
    assert result.estimates.alignment_se.isna().all()
    assert result.estimates.total_se.isna().all()


def test_observation_reordering_requires_matching_mapping_order(paired_inputs):
    reference, query, mapping = paired_inputs
    with pytest.raises(ValueError, match="observation order"):
        infer.fit(reference, query[::-1].copy(), mapping=mapping, backend="pooled", uncertainty="response")


def test_partial_support_restricts_output_knots_and_keeps_original_ids(paired_inputs):
    reference, query, mapping = paired_inputs
    mapping.reference_mask[[0, 3, 8]] = False
    mapping.query_mask[[2, 4, 17, 31]] = False
    result = infer.fit(reference, query, mapping=mapping, backend="pooled", genes=["gene_a"], k=65)
    assert set(result.estimates.knot_id) == set(reference.obs_names[mapping.reference_mask])
    assert result.metadata["n_reference_support"] == 37
    assert result.metadata["n_query_support"] == 36


def test_gene_family_keeps_nonestimable_constant_gene(paired_inputs):
    reference, query, mapping = paired_inputs
    for data in (reference, query):
        values = data.layers["counts"].toarray()
        values[:, 2] = 0
        data.layers["counts"] = sparse.csr_matrix(values)
    result = infer.fit(reference, query, mapping=mapping, backend="pooled", k=70, uncertainty="response")
    assert result.gene_summary.gene.tolist() == ["gene_a", "gene_b", "gene_c"]
    constant = result.gene_summary.set_index("gene").loc["gene_c"]
    assert constant.status == "constant_expression"
    assert constant.p == constant.q == 1.0
    assert result.estimates.loc[result.estimates.gene == "gene_c", "status"].eq("constant_expression").all()


def test_input_arrays_are_not_modified(paired_inputs):
    reference, query, mapping = paired_inputs
    reference_counts = reference.layers["counts"].toarray().copy()
    query_counts = query.layers["counts"].toarray().copy()
    draws = mapping.coordinate_draws.copy()
    infer.fit(reference, query, mapping=mapping, backend="pooled", genes=["gene_b"], k=70)
    np.testing.assert_array_equal(reference.layers["counts"].toarray(), reference_counts)
    np.testing.assert_array_equal(query.layers["counts"].toarray(), query_counts)
    np.testing.assert_array_equal(mapping.coordinate_draws, draws)
