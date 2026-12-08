"""Pairwise spatial mapping with a fixed reference and conditional uncertainty.

The optional mapping dependencies are imported only when fitting or sampling.
AnnData objects passed to :func:`fit` are never modified.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import copy
import importlib
import inspect
import random
import sys
import threading
from typing import Any

import numpy as np

__all__ = ["MapResult", "fit"]
_RUNTIME_LOCK = threading.RLock()
_PREP_KEYS = (
    "coords_ctrl_raw",
    "coords_ko_raw",
    "coords_ctrl_scaled",
    "coords_ko_scaled",
    "coord_min",
    "coord_max",
    "hvg_names",
    "excluded_hvg_genes",
    "gene_mean",
    "gene_std",
    "log_lib_ctrl",
    "log_lib_ko",
)


def _core():
    # Some optional libraries initialize their own helpers on first import.
    # Keep that initialization from consuming the caller's random streams.
    with _RUNTIME_LOCK:
        numpy_state, python_state = np.random.get_state(), random.getstate()
        torch = sys.modules.get("torch")
        torch_state = torch.get_rng_state().clone() if torch is not None else None
        try:
            return importlib.import_module("maise._mapping.core")
        except ImportError as exc:
            raise ImportError(
                "MAISE-map requires the optional mapping dependencies. Install "
                "maise[map] and a PyG sampler compatible with your PyTorch version; "
                "see the installation guide."
            ) from exc
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)
            if torch_state is not None:
                torch.set_rng_state(torch_state)


@contextmanager
def _runtime(core, *, seed, device):
    """Isolate the numerical core's device and RNG state across public calls."""
    torch = core.torch
    requested = torch.device(device)
    if requested.type not in {"cpu", "cuda"}:
        raise ValueError("device must be 'cpu' or a CUDA device such as 'cuda:0'.")
    if requested.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if requested.type == "cuda" and requested.index is not None:
        if requested.index >= torch.cuda.device_count():
            raise ValueError("Requested CUDA device index is unavailable.")
    with _RUNTIME_LOCK:
        previous_device, previous_seed = core.DEVICE, core.SEED
        numpy_state, random_state = np.random.get_state(), random.getstate()
        devices = (
            list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        )
        try:
            with torch.random.fork_rng(devices=devices):
                core.DEVICE = requested
                core.set_scalestko_seed(seed)
                yield
        finally:
            core.DEVICE, core.SEED = previous_device, previous_seed
            np.random.set_state(numpy_state)
            random.setstate(random_state)


def _integer(name, value, minimum=1):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _ids(value, name):
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")
    from pandas import isna

    if np.asarray(isna(raw), dtype=bool).any():
        raise ValueError(f"{name} contains missing identifiers.")
    ids = raw.astype(str)
    if len(set(ids.tolist())) != len(ids) or np.any(np.char.str_len(ids) == 0):
        raise ValueError(f"{name} must contain unique, nonempty identifiers.")
    if raw.dtype.kind in "fc" and not np.isfinite(raw).all():
        raise ValueError(f"{name} contains missing identifiers.")
    if raw.dtype.kind == "O" and any(
        x is None or (isinstance(x, float) and not np.isfinite(x)) for x in raw
    ):
        raise ValueError(f"{name} contains missing identifiers.")
    return ids.copy()


def _coordinates(value, n, name):
    coords = np.asarray(value, dtype=float)
    if coords.shape != (n, 2) or not np.isfinite(coords).all():
        raise ValueError(f"{name} must be finite with shape ({n}, 2).")
    return coords.copy()


def _input(adata, role, counts_layer, spatial_key):
    from anndata import AnnData
    from scipy import sparse

    if not isinstance(adata, AnnData):
        raise TypeError(f"{role} must be an AnnData object.")
    if adata.isbacked:
        raise ValueError(f"{role} must be loaded into memory before fitting.")
    if adata.n_obs < 12 or adata.n_vars < 2:
        raise ValueError(f"{role} needs at least 12 observations and 2 genes.")
    ids = _ids(adata.obs_names, f"{role}.obs_names")
    _ids(adata.var_names, f"{role}.var_names")
    if spatial_key not in adata.obsm:
        raise ValueError(f"{role}.obsm[{spatial_key!r}] is missing.")
    coords = _coordinates(adata.obsm[spatial_key], adata.n_obs, f"{role} coordinates")
    if np.linalg.matrix_rank(coords - coords.mean(axis=0)) < 2:
        raise ValueError(f"{role} coordinates must span two spatial dimensions.")
    if counts_layer is None:
        counts = adata.X
    elif counts_layer in adata.layers:
        counts = adata.layers[counts_layer]
    else:
        raise ValueError(
            f"{role}.layers[{counts_layer!r}] is missing. Provide raw counts there "
            "or use counts_layer=None when X contains raw counts."
        )
    values = counts.data if sparse.issparse(counts) else np.asarray(counts)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{role} counts must be finite and nonnegative.")
    if not np.allclose(values, np.rint(values), atol=1e-6, rtol=0):
        raise ValueError(f"{role} counts must be unnormalized integer-valued counts.")
    if np.any(np.asarray(counts.sum(axis=1)).ravel() <= 0):
        raise ValueError(f"{role} contains observations with zero total counts.")
    prepared = AnnData(X=counts.copy(), obs=adata.obs.copy(), var=adata.var.copy())
    prepared.obsm[spatial_key] = coords.copy()
    return prepared, ids, coords


def _freeze(tool, constructor):
    return {
        "constructor": copy.deepcopy(constructor),
        "prep": {key: copy.deepcopy(tool.prep[key]) for key in _PREP_KEYS},
        "mapping": copy.deepcopy(tool.mapping),
        "superpoints": copy.deepcopy(tool.superpoints),
        "anchors": tool.anchors.copy(deep=True),
        "results": {
            key: copy.deepcopy(value)
            for key, value in tool.results.items()
            if key.startswith(("enc_", "z_"))
        },
        "graphsage_training": copy.deepcopy(tool.graphsage_training),
    }


def _hydrate(state):
    core = _core()
    tool = core.Phase2ScaleSTKOToolkit.__new__(core.Phase2ScaleSTKOToolkit)
    # Construction validates all options but is isolated from the caller's RNG.
    with _runtime(core, seed=int(state["constructor"]["seed"]), device="cpu"):
        core.Phase2ScaleSTKOToolkit.__init__(tool, **state["constructor"])
    for name in (
        "prep",
        "mapping",
        "superpoints",
        "anchors",
        "results",
        "graphsage_training",
    ):
        setattr(tool, name, copy.deepcopy(state[name]))
    from ._mapping.transforms import apply_rigid_transform

    rigid = apply_rigid_transform(
        tool.prep["coords_ko_scaled"], tool.mapping["R0"], tool.mapping["t0"]
    )
    transform = tool.mapping.get("tps")
    if transform is None:
        raise ValueError("Saved mapping has no accepted TPS transform.")
    replay = transform.transform(rigid)
    if not np.allclose(replay, tool.mapping["coords_ko_aligned"], atol=1e-7, rtol=0):
        raise ValueError("Saved mapping failed canonical-coordinate replay.")
    return tool


@dataclass
class MapResult:
    """Mapping in a joint normalized coordinate frame.

    ``coordinate_draws`` contains joint query-coordinate fields conditional on
    the fitted encoder and fixed reference. It is ``None`` until sampled.
    The frozen state can replay alignment and resample coordinates without
    retraining; it is not a neural training checkpoint for new datasets.
    """

    reference_ids: np.ndarray
    query_ids: np.ndarray
    reference_coordinates: np.ndarray
    query_coordinates: np.ndarray
    reference_mask: np.ndarray
    query_mask: np.ndarray
    original_reference_coordinates: np.ndarray
    original_query_coordinates: np.ndarray
    coordinate_draws: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    _frozen_state: dict[str, Any] | None = field(default=None, repr=False)

    def __post_init__(self):
        self.reference_ids = _ids(self.reference_ids, "reference_ids")
        self.query_ids = _ids(self.query_ids, "query_ids")
        for role, n in (
            ("reference", len(self.reference_ids)),
            ("query", len(self.query_ids)),
        ):
            for prefix in ("", "original_"):
                name = f"{prefix}{role}_coordinates"
                setattr(self, name, _coordinates(getattr(self, name), n, name))
            mask = np.asarray(getattr(self, f"{role}_mask"))
            if mask.shape != (n,) or mask.dtype.kind != "b":
                raise ValueError(
                    f"{role}_mask must be a boolean array with shape ({n},)."
                )
            setattr(self, f"{role}_mask", mask.copy())
        if self.coordinate_draws is not None:
            draws = np.asarray(self.coordinate_draws, dtype=float)
            if (
                draws.ndim != 3
                or draws.shape[1:] != (len(self.query_ids), 2)
                or len(draws) < 2
                or not np.isfinite(draws).all()
            ):
                raise ValueError(
                    "coordinate_draws must be finite with shape (B >= 2, n_query, 2)."
                )
            self.coordinate_draws = draws.copy()
        self.metadata = copy.deepcopy(self.metadata)

    @property
    def query_to_reference_indices(self):
        """Candidate reference row indices for every query observation.

        The returned ``(n_query, n_candidates)`` array indexes rows of the
        original reference AnnData passed to :func:`fit`. Query rows follow
        ``query_ids``. Use ``query_mask`` to select accepted mapping support.
        """
        if self._frozen_state is None:
            raise ValueError("This result has no fitted candidate correspondences.")
        return np.asarray(
            self._frozen_state["mapping"]["ko_to_ctrl"]["cand_idx"], dtype=np.int64
        ).copy()

    @property
    def query_to_reference_weights(self):
        """Soft candidate weights paired with ``query_to_reference_indices``.

        Query rows and candidate columns use the same order as the index array.
        Use ``query_mask`` to select accepted mapping support.
        """
        if self._frozen_state is None:
            raise ValueError("This result has no fitted candidate correspondences.")
        return np.asarray(
            self._frozen_state["mapping"]["ko_to_ctrl"]["map_w"], dtype=float
        ).copy()

    def sample_coordinates(self, n_draws=100, seed=42):
        """Generate and return conditional pair-posterior coordinate fields.

        The fitted encoder and reference coordinates remain fixed. Failed or
        fallback draws are rejected.
        """
        n_draws = _integer("n_draws", n_draws, 2)
        seed = _integer("seed", seed, 0)
        if self._frozen_state is None:
            raise ValueError("This result has no frozen mapping state for resampling.")
        tool = _hydrate(self._frozen_state)
        tool.estimate_alignment_uncertainty_pair_posterior(
            B=n_draws,
            seed=seed,
            store_samples=True,
            store_pair_samples=False,
        )
        uq = tool.results["alignment_uq"]
        draws = np.asarray(uq["aligned_samples"], dtype=float)
        if (
            draws.shape != (n_draws, len(self.query_ids), 2)
            or not np.isfinite(draws).all()
        ):
            raise RuntimeError(
                "Coordinate sampling did not produce every requested finite draw."
            )
        if int(uq.get("anchor_fallback_count", 0)):
            raise RuntimeError(
                "Pair-posterior sampling required fallback anchors; draws were not accepted."
            )
        self.coordinate_draws = draws
        self.metadata["uncertainty"] = {
            "method": "conditional_pair_posterior",
            "n_draws": n_draws,
            "seed": seed,
            "reference_fixed": True,
            "encoder_refitted": False,
            "n_draws_kept": int(uq["bootstrap_repeats_kept"]),
            "anchor_fallback_count": int(uq.get("anchor_fallback_count", 0)),
        }
        return self.coordinate_draws

    def to_state(self):
        """Return the non-executable state consumed by :mod:`maise.io`."""
        return {
            "kind": "map",
            "schema_version": 1,
            **{
                name: copy.deepcopy(getattr(self, name))
                for name in (
                    "reference_ids",
                    "query_ids",
                    "reference_coordinates",
                    "query_coordinates",
                    "reference_mask",
                    "query_mask",
                    "original_reference_coordinates",
                    "original_query_coordinates",
                    "coordinate_draws",
                    "metadata",
                )
            },
            "frozen_state": copy.deepcopy(self._frozen_state),
        }

    @classmethod
    def from_state(cls, state):
        """Restore a validated result without importing the training backend."""
        if state.get("kind") != "map" or state.get("schema_version") != 1:
            raise ValueError("Unsupported MAISE mapping state schema.")
        names = (
            "reference_ids",
            "query_ids",
            "reference_coordinates",
            "query_coordinates",
            "reference_mask",
            "query_mask",
            "original_reference_coordinates",
            "original_query_coordinates",
            "coordinate_draws",
            "metadata",
        )
        missing = set(names) - set(state)
        if missing:
            raise ValueError(f"Incomplete mapping state: missing {sorted(missing)}.")
        frozen = copy.deepcopy(state.get("frozen_state"))
        if frozen is not None:
            required = {
                "constructor",
                "prep",
                "mapping",
                "superpoints",
                "anchors",
                "results",
                "graphsage_training",
            }
            if not isinstance(frozen, dict) or required - set(frozen):
                raise ValueError("Incomplete frozen mapping state.")
        result = cls(**{name: state[name] for name in names}, _frozen_state=frozen)
        if frozen is not None:
            if not np.array_equal(
                result.reference_coordinates, frozen["mapping"]["coords_ctrl_ref"]
            ):
                raise ValueError(
                    "Reference coordinates do not match the frozen mapping state."
                )
            if not np.array_equal(
                result.query_coordinates, frozen["mapping"]["coords_ko_aligned"]
            ):
                raise ValueError(
                    "Query coordinates do not match the frozen mapping state."
                )
        return result

    def save(self, path):
        """Write a safe HDF5 result through :func:`maise.io.save`."""
        from .io import save

        return save(self, path)


def fit(
    reference,
    query,
    *,
    counts_layer="counts",
    spatial_key="spatial",
    seed=42,
    device="cpu",
    **model_options,
):
    """Fit MAISE-map to two AnnData objects with raw counts and 2-D coordinates.

    Parameters
    ----------
    reference, query : anndata.AnnData
        Reference and query slices, with unique observation/gene identifiers.
    counts_layer : str or None
        Raw-count layer. Use ``None`` explicitly to read raw counts from ``X``.
    spatial_key : str
        Key of the finite ``(n_obs, 2)`` spatial matrix in ``obsm``.
    seed : int
        Nonnegative random seed. Calling fit preserves the caller's RNG state.
    device : str
        ``cpu`` or a CUDA device. A working PyG NeighborLoader sampler is required.
    **model_options
        Numerical options such as ``n_epochs``, ``n_top_genes``, ``hidden``,
        ``pool_super_ctrl``, ``pool_super_ko`` and ``tps_ridge``. Only the
        conformal TPS path is supported; labels and alternate backends are not
        enabled. Defaults retain the established 60-epoch mapping model.

    Returns
    -------
    MapResult
        Aligned coordinates, support masks, diagnostic metadata and reloadable
        conditional-UQ state. The original count matrices are not changed.
    """
    seed = _integer("seed", seed, 0)
    if not isinstance(spatial_key, str) or not spatial_key:
        raise ValueError("spatial_key must be a nonempty string.")
    if counts_layer is not None and (
        not isinstance(counts_layer, str) or not counts_layer
    ):
        raise ValueError("counts_layer must be a nonempty string or None.")
    ref, ref_ids, ref_coords = _input(reference, "reference", counts_layer, spatial_key)
    qry, qry_ids, qry_coords = _input(query, "query", counts_layer, spatial_key)
    if len(set(ref.var_names) & set(qry.var_names)) < 2:
        raise ValueError("Reference and query need at least two common genes.")
    if (
        model_options.pop("alignment_method", "conformal_tps_gate")
        != "conformal_tps_gate"
    ):
        raise ValueError("Only alignment_method='conformal_tps_gate' is supported.")
    core = _core()
    signature = inspect.signature(core.Phase2ScaleSTKOToolkit)
    unknown = set(model_options) - set(signature.parameters)
    if unknown:
        raise TypeError(f"Unsupported MAISE-map options: {sorted(unknown)}.")
    options = {**model_options, "spatial_key": spatial_key, "seed": seed}
    for name in (
        "n_top_genes",
        "n_epochs",
        "train_batch_size",
        "infer_batch_size",
        "hidden",
        "z_shared",
        "z_ko",
        "n_programs",
        "k_graph",
        "pool_super_ctrl",
        "pool_super_ko",
        "max_anchors",
        "soft_k_candidates",
    ):
        if name in options:
            options[name] = _integer(name, options[name])
    core._require_pyg_for_phase2()
    import torch_geometric.typing as pyg_typing

    if not (pyg_typing.WITH_PYG_LIB or pyg_typing.WITH_TORCH_SPARSE):
        raise ImportError(
            "MAISE-map requires a working PyG sampler (pyg-lib or torch-sparse) compatible with PyTorch."
        )
    with _runtime(core, seed=seed, device=device):
        tool = core.Phase2ScaleSTKOToolkit(**options)
        tool.fit(ref, qry).align()
        if tool.mapping.get("tps") is None:
            raise RuntimeError(
                "Mapping did not accept a TPS transform; inspect the input geometry and support settings."
            )
        constructor = {
            name: copy.deepcopy(getattr(tool, name)) for name in signature.parameters
        }
        frozen = _freeze(tool, constructor)
    metadata = {
        "method": "conformal_tps_gate",
        "coordinate_space": "joint_minmax",
        "coordinate_min": np.asarray(tool.prep["coord_min"]).copy(),
        "coordinate_max": np.asarray(tool.prep["coord_max"]).copy(),
        "seed": seed,
        "device": str(device),
        "counts_layer": counts_layer,
        "spatial_key": spatial_key,
        "reference_fixed": True,
        "labels_used": False,
        "hvg_names": np.asarray(tool.prep["hvg_names"], dtype=str).copy(),
        "training": copy.deepcopy(tool.graphsage_training),
        "alignment": copy.deepcopy(tool.mapping.get("tps_metadata", {})),
        "uncertainty": None,
    }
    return MapResult(
        reference_ids=ref_ids,
        query_ids=qry_ids,
        reference_coordinates=tool.mapping["coords_ctrl_ref"],
        query_coordinates=tool.mapping["coords_ko_aligned"],
        reference_mask=np.asarray(
            tool.mapping["ctrl_to_ko"]["mapped_mask"], dtype=bool
        ),
        query_mask=np.asarray(tool.mapping["ko_to_ctrl"]["mapped_mask"], dtype=bool),
        original_reference_coordinates=ref_coords,
        original_query_coordinates=qry_coords,
        metadata=metadata,
        _frozen_state=frozen,
    )
