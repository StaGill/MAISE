"""Versioned, non-executable HDF5 persistence for MAISE results."""
from __future__ import annotations

import hashlib
import hmac
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def _write(parent, name, value):
    group = parent.create_group(name)
    if value is None:
        group.attrs["kind"] = "none"
    elif isinstance(value, dict):
        group.attrs["kind"] = "dict"
        for i, (key, child) in enumerate(value.items()):
            if not isinstance(key, str):
                raise TypeError("Saved state dictionary keys must be strings.")
            sub = _write(group, str(i), child)
            sub.attrs["key"] = key
    elif isinstance(value, pd.DataFrame):
        group.attrs["kind"] = "frame"
        _write(group, "columns", value.columns.to_numpy(dtype=str))
        _write(group, "index", value.index.to_numpy())
        _write(group, "index_name", value.index.name)
        for i, column in enumerate(value.columns):
            _write(group, str(i), value[column].to_numpy())
    elif isinstance(value, (tuple, list)):
        group.attrs["kind"] = "tuple" if isinstance(value, tuple) else "list"
        for i, child in enumerate(value):
            _write(group, str(i), child)
    elif isinstance(value, np.ndarray):
        group.attrs["kind"] = "array"
        group.attrs["dtype"] = str(value.dtype)
        options = {"compression": "gzip", "compression_opts": 1} if value.ndim and value.size else {}
        if value.dtype.kind in "OUS":
            mask = pd.isna(value)
            if value.dtype.kind == "O" and any(not isinstance(x, (str, bytes)) and not pd.isna(x) for x in value.ravel()):
                raise TypeError("Object arrays must contain strings or missing values.")
            strings = np.where(mask, "", value).astype(str)
            group.create_dataset("value", data=strings.astype(object), dtype=h5py.string_dtype(), **options)
            group.create_dataset("missing", data=mask, **options)
        else:
            group.create_dataset("value", data=value, **options)
    elif isinstance(value, (str, int, float, bool, np.generic)):
        group.attrs["kind"] = "scalar"
        group.attrs["value"] = value.item() if isinstance(value, np.generic) else value
    elif type(value).__name__ == "ThinPlateSpline2D":
        group.attrs["kind"] = "tps"
        _write(group, "state", vars(value))
    else:
        raise TypeError(f"Unsupported saved value: {type(value).__name__}")
    return group


def _read(group):
    kind = group.attrs["kind"]
    if kind == "none":
        return None
    if kind == "scalar":
        value = group.attrs["value"]
        return value.item() if isinstance(value, np.generic) else value
    if kind == "array":
        dtype = np.dtype(group.attrs["dtype"])
        if dtype.kind in "OUS":
            values = np.asarray(group["value"].asstr()[()], dtype=object if dtype.kind == "O" else dtype)
            if dtype.kind == "O":
                values[np.asarray(group["missing"])] = np.nan
            return values
        return group["value"][()]
    if kind == "dict":
        return {group[key].attrs["key"]: _read(group[key]) for key in sorted(group, key=int)}
    if kind in ("tuple", "list"):
        values = [_read(group[key]) for key in sorted(group, key=int)]
        return tuple(values) if kind == "tuple" else values
    if kind == "frame":
        columns = _read(group["columns"])
        result = pd.DataFrame({c: _read(group[str(i)]) for i, c in enumerate(columns)}, index=_read(group["index"]))
        result.index.name = _read(group["index_name"])
        return result
    if kind == "tps":
        from ._mapping.transforms import ThinPlateSpline2D
        result = ThinPlateSpline2D.__new__(ThinPlateSpline2D)
        result.__dict__.update(_read(group["state"]))
        return result
    raise ValueError(f"Unknown saved state type: {kind}")


def save(result, path):
    """Save a result and its SHA-256 sidecar without overwriting existing files.

    Parameters
    ----------
    result
        A :class:`maise.map.MapResult` or :class:`maise.infer.InferenceResult`.
    path : str or pathlib.Path
        Destination HDF5 file. Keep the adjacent ``.sha256`` file with it.

    Returns
    -------
    pathlib.Path
        The saved HDF5 path.
    """
    path = Path(path)
    checksum = Path(str(path) + ".sha256")
    if path.exists() or checksum.exists():
        raise FileExistsError(f"Result already exists: {path}")
    state = result.to_state()
    if state.get("kind") not in {"map", "inference"} or state.get("schema_version") != 1:
        raise ValueError("Unsupported MAISE result state.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "x") as handle:
        handle.attrs["schema"] = "maise-result-v1"
        _write(handle, "state", state)
        handle.attrs["complete"] = True
    with checksum.open("x") as stream:
        stream.write(_digest(path) + "\n")
    return path


def load(path):
    """Verify and load a MAISE result from HDF5 and its checksum sidecar.

    The format stores numeric state, not executable Python pickles.
    """
    path = Path(path)
    checksum = Path(str(path) + ".sha256")
    if not checksum.is_file():
        raise ValueError("Missing result SHA-256 sidecar.")
    expected = checksum.read_text().strip()
    if len(expected) != 64 or not hmac.compare_digest(expected, _digest(path)):
        raise ValueError("Result SHA-256 mismatch.")
    with h5py.File(path, "r") as handle:
        if handle.attrs.get("schema") != "maise-result-v1" or not handle.attrs.get("complete"):
            raise ValueError("Unsupported or incomplete MAISE result.")
        state = _read(handle["state"])
    if state.get("schema_version") != 1:
        raise ValueError("Unsupported result schema version.")
    if state.get("kind") == "map":
        from .map import MapResult
        return MapResult.from_state(state)
    if state.get("kind") == "inference":
        from .infer import InferenceResult
        return InferenceResult.from_state(state)
    raise ValueError("Unknown MAISE result kind.")
