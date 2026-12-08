"""Opt-in exact neighbours at fixed targets, with legacy top-k fallbacks.

For a complete coordinate draw bank with maximum displacement D, every draw's
k nearest neighbours lie within canonical distance r_k + 2D of a fixed target.
The bound is not valid for moving targets. Candidate distances are evaluated
with the same torch cdist kernel as the brute-force reference, never an
approximate nearest-neighbour index. Ambiguous distance ordering falls back
to the reference on the original target chunk, including its top-k tie order.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import time
from typing import Callable, Iterable

import numpy as np
from scipy.spatial import cKDTree
import torch


def _hash_array(digest, value: np.ndarray) -> None:
    value = np.ascontiguousarray(value)
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(np.asarray(value.shape, dtype="<i8").tobytes())
    digest.update(memoryview(value).cast("B"))


def array_sha256(value: np.ndarray) -> str:
    digest = hashlib.sha256()
    _hash_array(digest, value)
    return digest.hexdigest()


def _geometry_numpy(dtype: torch.dtype):
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("Exact neighbour backends support float32 or float64 geometry.")
    return np.float32 if dtype == torch.float32 else np.float64


def _maximum_displacement(points: np.ndarray, canonical: np.ndarray) -> float:
    # Long-double subtraction/hypot avoid overflow before the conservative cast.
    with np.errstate(over="ignore", invalid="ignore"):
        delta = points.astype(np.longdouble) - canonical.astype(np.longdouble)
        value = np.max(np.hypot(delta[:, 0], delta[:, 1]))
    if value == 0:
        return 0.0
    if value >= np.finfo(np.float64).max:
        return float("inf")
    return float(np.nextafter(float(value), np.inf))


class DrawBankDigest:
    """Streaming ordered fingerprint of full, unquantized float64 draw arrays."""

    def __init__(self, shape: tuple[int, int]):
        self.shape = shape
        self.count = 0
        self._digest = hashlib.sha256(b"spavcm-full-coordinate-stream-v1")

    def update(self, draw: np.ndarray) -> np.ndarray:
        draw = np.asarray(draw, dtype="<f8")
        if draw.shape != self.shape or not np.isfinite(draw).all():
            raise ValueError("Every coordinate draw must be a finite (N, 2) array.")
        _hash_array(self._digest, draw)
        self.count += 1
        return draw

    def hexdigest(self) -> str:
        return self._digest.hexdigest()


@dataclass(frozen=True)
class DrawBankBound:
    canonical_sha256: str
    draw_bank_sha256: str
    n_draws: int
    shape: tuple[int, int]
    geometry_dtype: str
    max_displacement: float

    def validate(self, coords: np.ndarray, dtype: torch.dtype) -> None:
        if (self.shape != coords.shape or self.geometry_dtype != str(dtype)
                or self.canonical_sha256 != array_sha256(np.asarray(coords, dtype="<f8"))):
            raise ValueError("Draw-bank bound does not match canonical coordinates/geometry dtype.")
        if math.isnan(self.max_displacement) or self.max_displacement < 0:
            raise ValueError("Draw-bank displacement bound must be nonnegative.")

    def verify_stream(self, digest: DrawBankDigest) -> None:
        if self.n_draws != digest.count or self.draw_bank_sha256 != digest.hexdigest():
            raise ValueError("Draw-bank count/hash differs from the complete bound scan.")

    def manifest(self) -> dict:
        result = asdict(self)
        # An infinite bound safely disables pruning, and remains strict JSON.
        if not math.isfinite(self.max_displacement):
            result["max_displacement"] = None
            result["displacement_overflow"] = True
        return result


def scan_draw_bank(
    coords: np.ndarray, draws: Iterable[np.ndarray], *,
    geometry_dtype: torch.dtype = torch.float64,
) -> DrawBankBound:
    """Consume the *entire* intended draw stream, with one-array memory usage.

    Supply a fresh stream to the fit; generators are not rewound or retained.
    Hashes include row order and every original float64 coordinate. D bounds
    the actual rounded geometry used by the requested backend, not a quantile.
    """
    coords = np.asarray(coords, dtype="<f8")
    if coords.ndim != 2 or coords.shape[1] != 2 or not len(coords) or not np.isfinite(coords).all():
        raise ValueError("Canonical coordinates must be finite nonempty (N, 2).")
    np_dtype = _geometry_numpy(geometry_dtype)
    with np.errstate(over="ignore"):
        canonical = coords.astype(np_dtype).astype(np.float64)
    if not np.isfinite(canonical).all():
        raise ValueError("Canonical coordinates overflow the geometry dtype.")
    digest = DrawBankDigest(coords.shape)
    maximum = 0.0
    for draw in draws:
        with np.errstate(over="ignore"):
            draw = digest.update(draw).astype(np_dtype).astype(np.float64)
        if not np.isfinite(draw).all():
            raise ValueError("Coordinate draw overflows the geometry dtype.")
        maximum = max(maximum, _maximum_displacement(draw, canonical))
    return DrawBankBound(array_sha256(coords), digest.hexdigest(), digest.count,
                         coords.shape, str(geometry_dtype), maximum)


class ExactNeighborSearch:
    """Shared fixed-target search; ``brute_force`` is the original knn callback.

    ``ckdtree`` builds an exact CPU tree per query, then reevaluates distances
    on the fit device. ``bounded`` builds a canonical candidate cache and
    evaluates only those candidates on CPU/CUDA. The byte budget bounds the
    candidate cache and candidate work buffers separately; legacy fallbacks
    retain the caller's knn_chunk memory footprint, as do the M-by-k outputs.
    """

    def __init__(
        self, canonical: torch.Tensor, targets: torch.Tensor, k: int, chunk: int,
        *, backend: str, brute_force: Callable, max_displacement: float = 0.0,
        candidate_budget_bytes: int = 64 << 20,
    ):
        if backend not in ("ckdtree", "bounded"):
            raise ValueError("Unknown exact neighbour backend.")
        _geometry_numpy(canonical.dtype)
        if (canonical.ndim != 2 or canonical.shape[1] != 2 or targets.ndim != 2
                or targets.shape[1] != 2 or not len(targets)
                or not 1 <= k <= len(canonical) or chunk < 1 or candidate_budget_bytes < 1):
            raise ValueError("Invalid coordinates, k, chunks or candidate byte budget.")
        if targets.dtype != canonical.dtype or targets.device != canonical.device:
            raise ValueError("Canonical and target geometry must share dtype and device.")
        if not torch.isfinite(canonical).all() or not torch.isfinite(targets).all():
            raise ValueError("Geometry must be finite.")
        if math.isnan(max_displacement) or max_displacement < 0:
            raise ValueError("Displacement bound must be nonnegative.")
        self.canonical = canonical.detach().cpu().numpy().astype(np.float64, copy=True)
        self.targets_np = targets.detach().cpu().numpy().astype(np.float64, copy=True)
        self.targets = targets.detach().clone()
        self.k, self.chunk, self.backend = int(k), int(chunk), backend
        self.brute_force = brute_force
        self.bound = max_displacement
        self.budget = int(candidate_budget_bytes)
        self.candidates: list[np.ndarray | None] = [None] * len(targets)
        self.candidate_tree = None
        self.candidate_radii = None
        self.candidate_counts = np.zeros(len(targets), dtype=np.int64)
        self.qc = {
            "backend": backend, "query_calls": 0, "bound_checks": 0,
            "bound_violation_draws": 0, "fallback_targets": 0,
            "fallback_chunks": 0, "fallback_reasons": {}, "query_seconds": 0.0,
            "bound_check_seconds": 0.0, "candidate_build_seconds": 0.0,
            "candidate_budget_bytes": self.budget, "candidate_cache_bytes": 0,
            "candidate_lists_rebuilt": 0,
            "max_observed_displacement": 0.0,
        }
        if backend == "bounded":
            self._build_candidates()

    def _tolerance(self, points: np.ndarray) -> float:
        scale = max(float(np.max(np.abs(points))), float(np.max(np.abs(self.targets_np))), 1.0)
        return 64.0 * torch.finfo(self.targets.dtype).eps * scale

    def _build_candidates(self) -> None:
        started = time.perf_counter()
        n = len(self.canonical)
        tol = self._tolerance(self.canonical)
        counts = np.zeros(len(self.targets), dtype=np.int64)
        used = 0
        self._candidate_unavailable = "candidate_budget"
        try:
            if not math.isfinite(self.bound):
                raise FloatingPointError("Nonfinite displacement radius.")
            tree = cKDTree(self.canonical)
            # Query only order k (not all k columns) when constructing radii.
            radius = tree.query(self.targets_np, k=[self.k], eps=0, workers=1)[0][:, 0]
            with np.errstate(over="ignore", invalid="ignore"):
                radius = np.nextafter(radius + 2.0 * self.bound + tol, np.inf)
            if not np.isfinite(radius).all():
                raise FloatingPointError("Candidate radius overflow.")
            counts = tree.query_ball_point(self.targets_np, radius, eps=0, workers=1, return_length=True)
            self.candidate_tree, self.candidate_radii = tree, radius
            # Budget for Python's temporary list of integers as well as stored IDs.
            for row, count in enumerate(counts):
                cost = 8 * int(count)
                if count < self.k or 64 * int(count) > self.budget or used + cost > self.budget:
                    continue
                indices = np.asarray(tree.query_ball_point(self.targets_np[row], radius[row],
                                                           eps=0, workers=1), dtype=np.int64)
                self.candidates[row] = indices
                used += cost
        except (ValueError, FloatingPointError, OverflowError):
            self.candidates = [None] * len(self.targets)
            self.candidate_tree = None
            self._candidate_unavailable = "radius_overflow"
        self.candidate_counts = counts
        cached = [x for x in self.candidates if x is not None]
        self.qc.update({
            "candidate_count_min": int(np.min(counts)), "candidate_count_max": int(np.max(counts)),
            "candidate_count_mean": float(np.mean(counts)),
            "candidate_fraction_mean": float(np.mean(counts) / n),
            "candidate_cached_targets": len(cached),
            "candidate_cache_bytes": sum(x.nbytes for x in cached),
            "candidate_build_seconds": time.perf_counter() - started,
        })

    def _fallback(self, points, start, stop, reason):
        self.qc["fallback_targets"] += stop - start
        self.qc["fallback_chunks"] += 1
        reasons = self.qc["fallback_reasons"]
        reasons[reason] = reasons.get(reason, 0) + stop - start
        return self.brute_force(points, self.targets[start:stop], self.k, self.chunk)

    def query(self, points: torch.Tensor, *, is_draw: bool = False):
        if points.shape != self.canonical.shape or points.dtype != self.targets.dtype or points.device != self.targets.device:
            raise ValueError("Query must share canonical shape, dtype and device.")
        if not torch.isfinite(points).all():
            raise ValueError("Query geometry must be finite.")
        if points.is_cuda:
            torch.cuda.synchronize(points.device)
        started = time.perf_counter()
        points_np = points.detach().cpu().numpy().astype(np.float64, copy=False)
        if not is_draw and not np.array_equal(points_np, self.canonical):
            raise ValueError("Noncanonical queries must be marked is_draw=True for bound validation.")
        tol = self._tolerance(points_np)
        unsafe_bound = False
        if self.backend == "bounded" and is_draw:
            checked = time.perf_counter()
            displacement = _maximum_displacement(points_np, self.canonical)
            self.qc["bound_checks"] += 1
            observed = self.qc["max_observed_displacement"]
            if not math.isfinite(displacement):
                self.qc["max_observed_displacement"] = None
                self.qc["displacement_overflow"] = True
            elif observed is not None:
                self.qc["max_observed_displacement"] = max(observed, displacement)
            # No slack for an underestimated D; use the complete reference instead.
            unsafe_bound = displacement > self.bound
            self.qc["bound_violation_draws"] += int(unsafe_bound)
            self.qc["bound_check_seconds"] += time.perf_counter() - checked
        tree = None
        if self.backend == "ckdtree":
            try:
                tree = cKDTree(points_np)
            except (ValueError, FloatingPointError, OverflowError):
                pass
        distances, indices = [], []
        for start in range(0, len(self.targets), self.chunk):
            stop = min(start + self.chunk, len(self.targets))
            reason = None
            if self.backend == "bounded":
                if unsafe_bound:
                    reason = "displacement_bound"
                elif self.candidate_tree is None:
                    reason = self._candidate_unavailable
                counts = self.candidate_counts[start:stop]
                get_candidates = lambda first, last: [self._candidate(start + row) for row in range(first, last)]
            else:
                if tree is None:
                    reason = "tree_overflow"
                counts = np.full(stop - start, min(self.k + 1, len(points)))
                get_candidates = lambda first, last: self._tree_candidates(tree, start + first, start + last, len(points))
            if reason is None:
                result, reason = self._evaluate_candidates(points, start, counts, get_candidates, tol)
            if reason is not None:
                result = self._fallback(points, start, stop, reason)
            distances.append(result[0])
            indices.append(result[1])
        if points.is_cuda:
            torch.cuda.synchronize(points.device)
        self.qc["query_calls"] += 1
        self.qc["query_seconds"] += time.perf_counter() - started
        return torch.cat(distances), torch.cat(indices)

    def _candidate(self, row):
        cached = self.candidates[row]
        if cached is not None:
            return cached
        self.qc["candidate_lists_rebuilt"] += 1
        return np.asarray(self.candidate_tree.query_ball_point(
            self.targets_np[row], self.candidate_radii[row], eps=0, workers=1), dtype=np.int64)

    def _tree_candidates(self, tree, start, stop, n):
        d, ids = tree.query(self.targets_np[start:stop], k=min(self.k + 1, n), eps=0, workers=1)
        ids, d = np.asarray(ids).reshape(stop - start, -1), np.asarray(d).reshape(stop - start, -1)
        if not np.isfinite(d).all() or np.any(ids >= n):
            raise FloatingPointError("Tree distance overflow.")
        return ids

    def _evaluate_candidates(self, points, start, counts, get_candidates, tol):
        distances, indices = [], []
        offset = 0
        while offset < len(counts):
            width, stop = 0, offset
            while stop < len(counts):
                next_width = max(width, int(counts[stop]))
                # IDs, host padding, gathered coordinates, distances and sorting.
                if (stop - offset + 1) * next_width * 64 > self.budget:
                    break
                width, stop = next_width, stop + 1
            if stop == offset or width < self.k:
                return None, "candidate_budget"
            padded = np.zeros((stop - offset, width), dtype=np.int64)
            lengths = []
            try:
                block_candidates = get_candidates(offset, stop)
            except (ValueError, FloatingPointError, OverflowError):
                return None, "tree_overflow"
            for row, candidate in enumerate(block_candidates):
                padded[row, :len(candidate)] = candidate
                lengths.append(len(candidate))
            idx = torch.as_tensor(padded, device=points.device)
            distances_block = torch.cdist(self.targets[start + offset:start + stop, None], points[idx],
                                          compute_mode="donot_use_mm_for_euclid_dist")[:, 0, :]
            valid = torch.arange(width, device=points.device)[None] < torch.as_tensor(lengths, device=points.device)[:, None]
            distances_block = distances_block.masked_fill(~valid, float("inf"))
            values, order = torch.topk(distances_block, min(self.k + 1, width), dim=1,
                                      largest=False, sorted=True)
            if not torch.isfinite(values[:, :self.k]).all():
                return None, "distance_overflow"
            # Even internal ties change summation order; preserve the old top-k.
            if values.shape[1] > 1 and torch.any(values[:, 1:] - values[:, :-1] <= tol):
                return None, "ambiguous_distance_order"
            distances.append(values[:, :self.k])
            indices.append(torch.gather(idx, 1, order[:, :self.k]))
            offset = stop
        return (torch.cat(distances), torch.cat(indices)), None


__all__ = ["DrawBankBound", "DrawBankDigest", "ExactNeighborSearch", "array_sha256", "scan_draw_bank"]
