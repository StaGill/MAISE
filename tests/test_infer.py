from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from maise import infer


def paired_inputs(seed=42):
    rng = np.random.default_rng(seed)
    n = 32
    coords = rng.uniform(size=(n, 2))
    reference_counts = rng.poisson([7, 11, 30, 0], size=(n, 4)).astype(float)
    query_counts = rng.poisson([10, 8, 34, 0], size=(n, 4)).astype(float)
    var = pd.DataFrame(index=["GeneA", "GeneB", "LibraryGene", "Constant"])
    ref = ad.AnnData(sparse.csr_matrix(reference_counts), var=var.copy(),
        obs=pd.DataFrame({"covariate": rng.normal(size=n)}, index=[f"r{i}" for i in range(n)]))
    qry = ad.AnnData(sparse.csr_matrix(query_counts), var=var.copy(),
        obs=pd.DataFrame({"covariate": rng.normal(size=n)}, index=[f"q{i}" for i in range(n)]))
    ref.layers["counts"] = ref.X.copy()
    qry.layers["counts"] = qry.X.copy()
    qcoords = coords + rng.normal(0, .012, size=coords.shape)
    draws = qcoords[None] + rng.normal(0, .009, size=(5, n, 2))
    mapping = SimpleNamespace(reference_ids=np.asarray(ref.obs_names), query_ids=np.asarray(qry.obs_names),
        reference_coordinates=coords, query_coordinates=qcoords,
        reference_mask=np.ones(n, dtype=bool), query_mask=np.ones(n, dtype=bool), coordinate_draws=draws)
    return ref, qry, mapping


@pytest.mark.parametrize("backend", ["pooled", "mgwr"])
def test_both_backends_produce_common_result_contract(backend):
    ref, qry, mapping = paired_inputs()
    options = {"k": 40} if backend == "pooled" else {"fixed_bws": [40, 40], "max_iter": 150}
    result = infer.fit(ref, qry, mapping=mapping, backend=backend, genes=["GeneB", "GeneA"], **options)
    assert isinstance(result, infer.InferenceResult)
    assert result.estimates.shape[0] == 64
    assert (result.estimates.status == "ok").all(), result.metadata["failures"]
    assert list(result.gene_summary.gene) == ["GeneB", "GeneA"]
    assert result.estimates.effect.notna().all()
    assert np.all(result.estimates.total_se >= result.estimates.response_se)
    assert result.estimates.p.between(0, 1).all()
    assert result.gene_summary.q.between(0, 1).all()
    assert result.metadata["n_draws"] == 5
    assert result.metadata["expression_scale"] == "log1p_cp10k"
    if backend == "mgwr":
        assert result.metadata["bandwidths"]["GeneA"] == [40, 40]


def test_pooled_wrapper_matches_independent_preparation_and_numerical_core():
    from maise._inference.pooled import fit_pooled_single_scale
    ref, qry, mapping = paired_inputs()
    result = infer.fit(ref, qry, mapping=mapping, backend="pooled", genes=["GeneA"], k=40)
    raw = np.vstack([ref.layers["counts"].toarray(), qry.layers["counts"].toarray()])
    expression = np.log1p(1e4 * raw[:, :1] / raw.sum(axis=1, keepdims=True))
    scale = expression.std(axis=0)
    y = (expression - expression.mean(axis=0)) / scale
    x = np.column_stack([np.ones(64), np.repeat([-.5, .5], 32)])
    coords = np.vstack([mapping.reference_coordinates, mapping.query_coordinates])
    draws = [np.vstack([mapping.reference_coordinates, q]) for q in mapping.coordinate_draws]
    direct = fit_pooled_single_scale(coords, x, y, np.arange(32), 40, {"full": (0, 1)},
                                    fixed_rows=np.arange(64) < 32, draws=draws)["results"]["full"]
    np.testing.assert_allclose(result.estimates.effect, direct["beta_status"][:, 0] * scale[0], rtol=1e-10)
    np.testing.assert_allclose(result.estimates.total_se, direct["total_se"][:, 0] * scale[0], rtol=1e-10)
    np.testing.assert_allclose(result.estimates.p, direct["p_total"][:, 0], rtol=1e-10)


def test_mgwr_wrapper_matches_numerical_core():
    from maise._inference.mgwr import mgwr_fit, mgwr_selection_conditioned_alignment_uq
    ref, qry, mapping = paired_inputs()
    result = infer.fit(ref, qry, mapping=mapping, backend="mgwr", genes=["GeneA"],
                       fixed_bws=[40, 40], max_iter=150)
    raw = np.vstack([ref.layers["counts"].toarray(), qry.layers["counts"].toarray()])
    expression = np.log1p(1e4 * raw[:, 0] / raw.sum(axis=1))
    scale = expression.std()
    y = (expression - expression.mean()) / scale
    x = np.column_stack([np.ones(64), np.repeat([-.5, .5], 32)])
    coords = np.vstack([mapping.reference_coordinates, mapping.query_coordinates])
    draws = [np.vstack([mapping.reference_coordinates, q]) for q in mapping.coordinate_draws]
    point = mgwr_fit(coords, x, y, fit_idx=np.arange(32), fixed_bws=[40, 40], max_iter=150, show_progress=False)
    uq = mgwr_selection_conditioned_alignment_uq(coords, x, y, point, draws, fixed_coord_mask=np.arange(64) < 32)
    np.testing.assert_allclose(result.estimates.effect, point["betas_knot"][:, 1] * scale, rtol=1e-10)
    np.testing.assert_allclose(result.estimates.total_se, uq["total_se_knot"][:, 1] * scale, rtol=1e-10)
    np.testing.assert_allclose(result.estimates.p, uq["p_total_knot"][:, 1], rtol=1e-10)


@pytest.mark.parametrize("backend", ["pooled", "mgwr"])
def test_response_only_has_no_fabricated_alignment_uncertainty(backend):
    ref, qry, mapping = paired_inputs()
    mapping.coordinate_draws = None
    options = {"k": 40} if backend == "pooled" else {"fixed_bws": [40, 40], "max_iter": 150}
    result = infer.fit(ref, qry, mapping=mapping, backend=backend, genes=["GeneA"], uncertainty="response", **options)
    assert result.estimates.alignment_se.isna().all()
    assert result.estimates.total_se.isna().all()
    assert (result.estimates.status == "ok").all()
    assert result.metadata["n_draws"] == 0


@pytest.mark.parametrize("backend", ["pooled", "mgwr"])
def test_identical_draws_reduce_to_response_variance(backend):
    ref, qry, mapping = paired_inputs()
    mapping.coordinate_draws[:] = mapping.query_coordinates
    options = {"k": 40} if backend == "pooled" else {"fixed_bws": [40, 40], "max_iter": 150}
    result = infer.fit(ref, qry, mapping=mapping, backend=backend, genes=["GeneA"], **options)
    np.testing.assert_allclose(result.estimates.alignment_se, 0, atol=1e-14)
    np.testing.assert_allclose(result.estimates.total_se, result.estimates.response_se, rtol=1e-12)


def test_support_masks_targets_and_gene_family_are_preserved():
    ref, qry, mapping = paired_inputs()
    mapping.reference_mask[:3] = False
    mapping.query_mask[-2:] = False
    result = infer.fit(ref, qry, mapping=mapping, backend="pooled", genes=["GeneA", "Constant"],
                       k=40, target_indices=[8, 4, 7])
    assert list(result.estimates.knot_id.unique()) == ["r8", "r4", "r7"]
    assert len(result.estimates) == 6
    constant = result.gene_summary.set_index("gene").loc["Constant"]
    assert constant.status == "constant_expression"
    assert constant.p == constant.q == 1
    assert result.metadata["n_reference_support"] == 29
    assert result.metadata["n_query_support"] == 30


def test_total_requires_real_coordinate_draws():
    ref, qry, mapping = paired_inputs()
    mapping.coordinate_draws = None
    with pytest.raises(ValueError, match="requires mapping.coordinate_draws"):
        infer.fit(ref, qry, mapping=mapping, backend="pooled")


@pytest.mark.parametrize("bad", ["ids", "mask", "draw_shape", "negative_counts", "covariate"])
def test_invalid_data_contracts_fail_explicitly(bad):
    ref, qry, mapping = paired_inputs()
    kwargs = {}
    if bad == "ids":
        mapping.query_ids = mapping.query_ids[::-1]
    elif bad == "mask":
        mapping.query_mask = np.zeros(32, dtype=bool)
    elif bad == "draw_shape":
        mapping.coordinate_draws = mapping.coordinate_draws[:, :-1]
    elif bad == "negative_counts":
        ref.layers["counts"].data[0] = -1
    else:
        ref.obs["confounded"] = 0
        qry.obs["confounded"] = 1
        kwargs["covariates"] = ["confounded"]
    with pytest.raises(ValueError):
        infer.fit(ref, qry, mapping=mapping, backend="pooled", **kwargs)


def test_backend_and_backend_options_are_explicit():
    ref, qry, mapping = paired_inputs()
    with pytest.raises(TypeError, match="backend"):
        infer.fit(ref, qry, mapping=mapping)
    with pytest.raises(TypeError, match="Unsupported"):
        infer.fit(ref, qry, mapping=mapping, backend="pooled", max_iter=5)
    with pytest.raises(ValueError, match="bw_candidates"):
        infer.fit(ref, qry, mapping=mapping, backend="pooled", bw_candidates=[30])
    with pytest.raises(ValueError, match="cpu"):
        infer.fit(ref, qry, mapping=mapping, backend="mgwr", device="cuda")


def test_result_state_roundtrip():
    ref, qry, mapping = paired_inputs()
    result = infer.fit(ref, qry, mapping=mapping, backend="pooled", genes=["GeneA", "Constant"], k=40)
    restored = infer.InferenceResult.from_state(result.to_state())
    pd.testing.assert_frame_equal(restored.estimates, result.estimates)
    pd.testing.assert_frame_equal(restored.gene_summary, result.gene_summary)
    assert restored.metadata == result.metadata


def test_hdf5_result_roundtrip(tmp_path):
    from maise.io import load
    ref, qry, mapping = paired_inputs()
    result = infer.fit(ref, qry, mapping=mapping, backend="pooled", genes=["GeneA", "Constant"],
                       uncertainty="response", k=40)
    path = tmp_path / "inference.h5"
    result.save(path)
    restored = load(path)
    assert isinstance(restored, infer.InferenceResult)
    pd.testing.assert_frame_equal(restored.estimates, result.estimates)
    pd.testing.assert_frame_equal(restored.gene_summary, result.gene_summary)


def test_nonconverged_mgwr_is_retained_in_requested_gene_family():
    ref, qry, mapping = paired_inputs()
    result = infer.fit(ref, qry, mapping=mapping, backend="mgwr", genes=["GeneA", "GeneB"],
                       fixed_bws=[40, 40], max_iter=1, tol=1e-30)
    assert (result.gene_summary.status == "fit_failed").all()
    assert (result.gene_summary.p == 1).all()
    assert (result.gene_summary.q == 1).all()
    assert len(result.metadata["failures"]) == 2
