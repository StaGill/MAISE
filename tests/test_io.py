"""Safe result persistence, including explicit absence of uncertainty."""
from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from maise import io
from maise.infer import InferenceResult
from maise.map import MapResult


def _mapping(with_draws):
    reference = np.array([[0.0, 0.0], [1.0, 0.0], [.3, 1.0]], dtype=np.float64)
    query = np.array([[.1, .2], [.9, .8]], dtype=np.float64)
    draws = np.stack([query - .01, query, query + .01]) if with_draws else None
    return MapResult(
        reference_ids=np.array(["001", "reference_Ω", "cell/3"]),
        query_ids=np.array(["01", "query_Ω"]),
        reference_coordinates=reference,
        query_coordinates=query,
        reference_mask=np.array([True, False, True]),
        query_mask=np.array([True, True]),
        original_reference_coordinates=reference * 100,
        original_query_coordinates=query * 100 + 10,
        coordinate_draws=draws,
        metadata={"coordinate_space": "joint_minmax", "seed": 42},
    )


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, pd.NaT])
def test_mapping_rejects_missing_ids_before_string_conversion(missing):
    result = _mapping(False)
    state = result.to_state()
    state["reference_ids"] = np.array(["001", missing, "cell/3"], dtype=object)
    with pytest.raises(ValueError, match="identifiers|missing"):
        MapResult.from_state(state)


@pytest.mark.parametrize("with_draws", [False, True])
def test_mapping_roundtrip_preserves_ids_coordinates_and_uq_state(tmp_path, with_draws):
    original = _mapping(with_draws)
    path = io.save(original, tmp_path / "mapping.h5")
    loaded = io.load(path)
    for name in ("reference_ids", "query_ids", "reference_coordinates", "query_coordinates",
                 "original_reference_coordinates", "original_query_coordinates",
                 "reference_mask", "query_mask"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(original, name))
    assert loaded.reference_coordinates.dtype == np.float64
    assert loaded.metadata == original.metadata
    if with_draws:
        np.testing.assert_array_equal(loaded.coordinate_draws, original.coordinate_draws)
    else:
        assert loaded.coordinate_draws is None
    with pytest.raises(ValueError, match="frozen mapping state"):
        loaded.sample_coordinates(3)


def _inference():
    estimates = pd.DataFrame({
        "knot_id": ["01", "query_Ω"], "gene": ["GeneA", "GeneA"],
        "x": [0., .8], "y": [.2, .9], "effect": [.3, -.2],
        "response_se": [.1, .2], "alignment_se": [np.nan, np.nan],
        "total_se": [np.nan, np.nan], "df": [11., 12.],
        "t": [3., -1.], "p": [.01, .3], "status": ["ok", "ok"],
    })
    summary = pd.DataFrame({"gene": ["GeneA"], "p": [.02], "q": [.02], "status": ["ok"]})
    return InferenceResult(estimates, summary, {"backend": "pooled", "uncertainty": "response",
                                               "settings": {"k": 20}, "gene_ids": ["GeneA"]})


def test_inference_roundtrip_preserves_tables_and_uncomputed_fields(tmp_path):
    original = _inference()
    loaded = io.load(original.save(tmp_path / "inference.h5"))
    pd.testing.assert_frame_equal(original.estimates, loaded.estimates)
    pd.testing.assert_frame_equal(original.gene_summary, loaded.gene_summary)
    assert original.metadata == loaded.metadata
    assert loaded.estimates.total_se.isna().all()


def test_existing_result_is_never_overwritten(tmp_path):
    path = _inference().save(tmp_path / "inference.h5")
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        _inference().save(path)
    assert path.read_bytes() == before


def test_checksum_rejects_modified_artifact(tmp_path):
    path = _inference().save(tmp_path / "inference.h5")
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        byte = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([byte[0] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        io.load(path)


def test_missing_checksum_is_rejected(tmp_path):
    path = _inference().save(tmp_path / "inference.h5")
    sidecar = Path(str(path) + ".sha256")
    sidecar.rename(tmp_path / "detached.sha256")
    with pytest.raises(ValueError, match="Missing result SHA-256"):
        io.load(path)


@pytest.mark.parametrize("change", ["incomplete", "unknown_schema"])
def test_incomplete_or_incompatible_state_is_rejected_even_with_checksum(tmp_path, change):
    path = _inference().save(tmp_path / "inference.h5")
    with h5py.File(path, "r+") as handle:
        if change == "incomplete":
            handle.attrs["complete"] = False
        else:
            handle.attrs["schema"] = "unknown-result-schema"
    Path(str(path) + ".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest() + "\n")
    with pytest.raises(ValueError, match="Unsupported or incomplete"):
        io.load(path)
