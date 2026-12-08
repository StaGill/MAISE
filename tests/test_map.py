"""Mapping input, persistence and actual CPU backend contracts."""

from __future__ import annotations

import copy
import subprocess
import sys

import numpy as np
import pytest

from maise import datasets, map


def _minimal_result():
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    return map.MapResult(
        reference_ids=np.array(["r0", "r1", "r2"]),
        query_ids=np.array(["q0", "q1", "q2"]),
        reference_coordinates=xy,
        query_coordinates=xy + 0.01,
        reference_mask=np.array([True, True, False]),
        query_mask=np.array([True, True, True]),
        original_reference_coordinates=xy * 100,
        original_query_coordinates=(xy + 0.1) * 100,
    )


def test_map_import_is_lazy():
    process = subprocess.run(
        [
            sys.executable,
            "-c",
            "import maise.map; import sys; assert 'torch' not in sys.modules; assert 'scanpy' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr


def test_missing_count_layer_is_explicit():
    reference, query = datasets.synthetic_pair(6, 12)
    del reference.layers["counts"]
    with pytest.raises(ValueError, match="layers"):
        map.fit(reference, query)


@pytest.mark.parametrize(
    "corruption",
    ["duplicate_ids", "nan_coordinates", "negative_counts", "fractional_counts"],
)
def test_invalid_input_rejected_before_training(corruption):
    reference, query = datasets.synthetic_pair(6, 12)
    if corruption == "duplicate_ids":
        reference.obs_names = ["same"] * reference.n_obs
    elif corruption == "nan_coordinates":
        reference.obsm["spatial"][0, 0] = np.nan
    elif corruption == "negative_counts":
        reference.layers["counts"].data[0] = -1
    else:
        reference.layers["counts"] = reference.layers["counts"].astype(float)
        reference.layers["counts"].data[0] += 0.1
    with pytest.raises(ValueError):
        map.fit(reference, query)


def test_state_without_uq_stays_without_uq(tmp_path):
    from maise import io

    result = _minimal_result()
    result.save(tmp_path / "map.h5")
    restored = io.load(tmp_path / "map.h5")
    assert restored.coordinate_draws is None
    np.testing.assert_array_equal(restored.query_coordinates, result.query_coordinates)
    with pytest.raises(ValueError, match="frozen mapping state"):
        restored.sample_coordinates(3)


def test_state_schema_and_coordinate_draw_shape_rejected():
    state = _minimal_result().to_state()
    state["schema_version"] = 999
    with pytest.raises(ValueError, match="schema"):
        map.MapResult.from_state(state)
    state = _minimal_result().to_state()
    state["coordinate_draws"] = np.zeros((2, 2, 2))
    with pytest.raises(ValueError, match="coordinate_draws"):
        map.MapResult.from_state(state)


def test_tps_replay_exact():
    from maise._mapping.transforms import ThinPlateSpline2D

    xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]])
    target = xy + np.array([0.08, -0.03])
    tps = ThinPlateSpline2D.fit(xy, target, ridge=0.001)
    np.testing.assert_allclose(tps.transform(xy), target, atol=1e-6, rtol=0)


def test_actual_cpu_map_roundtrip_and_rng_preservation(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("scanpy")
    pyg = pytest.importorskip("torch_geometric.typing")
    if not (pyg.WITH_PYG_LIB or pyg.WITH_TORCH_SPARSE):
        pytest.skip("A matching optional PyG sampler is not installed.")
    import random
    import torch
    from maise import io

    reference, query = datasets.synthetic_pair(14, 48, overlap=1.0, effect_size=0)
    # Same observed expression isolates the mapping/serialization contract.
    query.X = reference.X.copy()
    query.layers["counts"] = reference.layers["counts"].copy()
    query.obsm["spatial"] = reference.obsm["spatial"] + [0.025, -0.015]
    before_ref, before_query = reference.copy(), query.copy()
    numpy_before = copy.deepcopy(np.random.get_state())
    python_before = random.getstate()
    torch_before = torch.get_rng_state().clone()
    result = map.fit(
        reference,
        query,
        n_epochs=2,
        n_top_genes=40,
        hidden=32,
        z_shared=8,
        z_ko=4,
        n_programs=8,
        pool_super_ctrl=80,
        pool_super_ko=80,
        train_batch_size=256,
        infer_batch_size=256,
    )
    assert (before_ref.layers["counts"] != reference.layers["counts"]).nnz == 0
    assert (before_query.layers["counts"] != query.layers["counts"]).nnz == 0
    np.testing.assert_array_equal(reference.obsm["spatial"], before_ref.obsm["spatial"])
    np.testing.assert_array_equal(query.obsm["spatial"], before_query.obsm["spatial"])
    np.testing.assert_array_equal(np.random.get_state()[1], numpy_before[1])
    assert np.random.get_state()[2:] == numpy_before[2:]
    assert random.getstate() == python_before
    assert torch.equal(torch.get_rng_state(), torch_before)
    assert result.coordinate_draws is None
    assert np.isfinite(result.query_coordinates).all()
    indices = result.query_to_reference_indices
    weights = result.query_to_reference_weights
    assert indices.shape == weights.shape
    assert indices.shape[0] == query.n_obs
    assert np.all((indices >= 0) & (indices < reference.n_obs))
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-6)
    draws = result.sample_coordinates(3, seed=19)
    assert draws.shape == (3, query.n_obs, 2)
    result.save(tmp_path / "fitted.h5")
    restored = io.load(tmp_path / "fitted.h5")
    np.testing.assert_array_equal(
        restored.reference_coordinates, result.reference_coordinates
    )
    np.testing.assert_array_equal(restored.query_coordinates, result.query_coordinates)
    np.testing.assert_array_equal(restored.query_to_reference_indices, indices)
    np.testing.assert_array_equal(restored.query_to_reference_weights, weights)
    np.testing.assert_array_equal(restored.sample_coordinates(3, seed=19), draws)


@pytest.mark.parametrize(
    "missing",
    [
        None,
        np.nan,
        pytest.param(__import__("pandas").NA, id="pd_na"),
        pytest.param(__import__("pandas").NaT, id="pd_nat"),
    ],
)
def test_result_rejects_missing_identifiers(missing):
    state = _minimal_result().to_state()
    state["reference_ids"] = np.array(["r0", missing, "r2"], dtype=object)
    with pytest.raises(ValueError, match="missing identifiers"):
        map.MapResult.from_state(state)
