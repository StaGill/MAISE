"""Conformal TPS mapping core extracted from the MAISE research implementation.

The GraphSAGE encoder, conformal support, thin-plate-spline transform and
conditional pair-posterior sampler implement the public mapping API.
"""

from __future__ import annotations
import os
import json
import hashlib
import math
import random
import time
import copy
from pathlib import Path
from typing import Optional, Dict, Any, Union
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
import anndata as ad
import scanpy as sc
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from .transforms import ThinPlateSpline2D, apply_rigid_transform, fit_rigid_transform
from .exceptions import InsufficientReciprocalAnchorsError

try:
    from torch_geometric.data import Data as PyGData
    from torch_geometric.loader import NeighborLoader
    from torch_geometric.nn import SAGEConv

    PYG_AVAILABLE = True
    PYG_IMPORT_ERROR = None
except ImportError as exc:
    PyGData = NeighborLoader = SAGEConv = None
    PYG_AVAILABLE = False
    PYG_IMPORT_ERROR = str(exc)
CHI2_2D_QUANTILES = {
    0.5: 1.38629436112,
    0.8: 3.21887582487,
    0.9: 4.60517018599,
    0.95: 5.99146454711,
    0.99: 9.21034037198,
}
SEED = 7
DEVICE = torch.device("cpu")
COORDINATE_NORMALIZATION_MODES = ("legacy_float32", "native_float64_then_float32_v1")


def set_scalestko_seed(seed):
    """Set every module-level RNG used by ScaleSTKO."""
    global SEED
    SEED = int(seed)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def _reset_phase2_inference_rng(seed):
    """Reset every RNG used by stochastic neighbor sampling at inference."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _require_pyg_for_phase2():
    if not PYG_AVAILABLE:
        msg = f"MAISE-map could not import torch_geometric: {PYG_IMPORT_ERROR}. Install the map dependencies and a PyG sampler matching your PyTorch build, as described in the installation guide, then restart Python."
        raise RuntimeError(msg)


def _to_dense(X):
    if sp.issparse(X):
        return X.toarray()
    return np.asarray(X)


def _safe_var_names(adata):
    adata = adata.copy()
    adata.var_names = adata.var_names.astype(str)
    adata.var_names_make_unique()
    return adata


def intersect_and_reorder(adata1, adata2):
    common = pd.Index(adata1.var_names).intersection(pd.Index(adata2.var_names))
    if len(common) == 0:
        raise ValueError("No common genes found between control and KO data.")
    return (adata1[:, common].copy(), adata2[:, common].copy())


def library_normalize_log1p(adata, target_sum=10000.0):
    adata = adata.copy()
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    return adata


def zscore_joint(X1, X2, eps=1e-06):
    Xcat = np.vstack([X1, X2])
    mean = Xcat.mean(axis=0, keepdims=True)
    std = Xcat.std(axis=0, keepdims=True)
    Xcat = (Xcat - mean) / (std + eps)
    return (Xcat[: len(X1)], Xcat[len(X1) :], mean, std)


def _coordinate_normalization_dtype(mode):
    if mode not in COORDINATE_NORMALIZATION_MODES:
        raise ValueError(f"Unknown coordinate_normalization_mode={mode!r}.")
    return np.float64 if mode == "native_float64_then_float32_v1" else np.float32


def get_joint_scaled_coords(c1, c2, *, coordinate_normalization_mode="legacy_float32"):
    """Joint minmax coordinates with an explicit opt-in native-precision mode.

    The legacy branch retains its original float32 arithmetic. The new mode
    keeps native coordinates and all minmax arithmetic in float64, rounding
    only the final normalized coordinates to the model's float32 input dtype.
    """
    C = np.vstack([c1, c2]).astype(
        _coordinate_normalization_dtype(coordinate_normalization_mode)
    )
    if C.ndim != 2 or C.shape[1] < 2 or (not np.all(np.isfinite(C[:, :2]))):
        raise ValueError(
            "Joint spatial coordinates must be finite with at least two axes."
        )
    mn = C.min(axis=0, keepdims=True)
    mx = C.max(axis=0, keepdims=True)
    span = mx - mn
    if np.any(span <= 1e-08):
        raise ValueError(
            "Joint spatial coordinate spans must exceed 1e-8 on every axis."
        )
    C_scaled = (C - mn) / span
    if coordinate_normalization_mode == "native_float64_then_float32_v1":
        C_scaled = C_scaled.astype(np.float32)
    return (C_scaled[: len(c1)], C_scaled[len(c1) :], mn, mx)


def normalize_rows(x, eps=1e-08):
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(n, eps, None)


def softmax_np(x, axis=1):
    x = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(x)
    return ex / np.clip(ex.sum(axis=axis, keepdims=True), 1e-12, None)


def _get_chi2_quantile_2d(level=0.9):
    level = float(level)
    keys = np.array(sorted(CHI2_2D_QUANTILES.keys()), dtype=np.float64)
    vals = np.array([CHI2_2D_QUANTILES[k] for k in keys], dtype=np.float64)
    if level <= keys.min():
        return float(vals[0])
    if level >= keys.max():
        return float(vals[-1])
    return float(np.interp(level, keys, vals))


def _safe_quantile(a, q, axis=None, default=0.0):
    a = np.asarray(a)
    if a.size == 0:
        if axis is None:
            return float(default)
        shp = list(a.shape)
        if axis is not None and len(shp) > 0:
            shp.pop(axis)
        return np.full(shp, default, dtype=np.float32)
    return np.quantile(a, q, axis=axis)


def _ellipse_axes_angle_from_cov(cov2, level=0.9, min_eig=1e-12):
    cov2 = np.asarray(cov2, dtype=np.float64).reshape(2, 2)
    evals, evecs = np.linalg.eigh(cov2)
    evals = np.clip(evals, min_eig, None)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    q = _get_chi2_quantile_2d(level)
    semi_major = float(np.sqrt(evals[0] * q))
    semi_minor = float(np.sqrt(evals[1] * q))
    angle_deg = float(np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0])))
    return (semi_major, semi_minor, angle_deg)


def _compute_pointwise_covariance(samples):
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 3 or samples.shape[2] != 2:
        raise ValueError("samples must have shape (B, N, 2)")
    B, N, _ = samples.shape
    cov = np.zeros((N, 2, 2), dtype=np.float32)
    mean = samples.mean(axis=0)
    if B <= 1:
        return (mean.astype(np.float32), cov)
    for i in range(N):
        cov[i] = np.cov(samples[:, i, :].T).astype(np.float32)
    return (mean.astype(np.float32), cov)


def _select_representative_spot_indices(score, n_each=5):
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    n = int(score.size)
    if n == 0:
        return {
            "high": np.array([], dtype=np.int32),
            "medium": np.array([], dtype=np.int32),
            "low": np.array([], dtype=np.int32),
            "combined": np.array([], dtype=np.int32),
            "labels": np.array([], dtype=object),
        }
    n_each = int(max(1, n_each))
    order_desc = np.argsort(score)[::-1]
    order_asc = np.argsort(score)
    n_take = min(n_each, n)
    high = order_desc[:n_take].astype(np.int32)
    low = order_asc[:n_take].astype(np.int32)
    remaining = np.setdiff1d(
        np.arange(n, dtype=np.int32), np.union1d(high, low), assume_unique=False
    )
    if remaining.size == 0:
        medium = np.array([], dtype=np.int32)
    else:
        median_score = float(np.median(score))
        medium_order = remaining[np.argsort(np.abs(score[remaining] - median_score))]
        medium = medium_order[: min(n_take, remaining.size)].astype(np.int32)
    combined = np.concatenate([high, medium, low]).astype(np.int32)
    labels = np.array(
        ["high"] * len(high) + ["medium"] * len(medium) + ["low"] * len(low),
        dtype=object,
    )
    return {
        "high": high,
        "medium": medium,
        "low": low,
        "combined": combined,
        "labels": labels,
    }


def preprocess_for_scalestko(
    adata_ctrl,
    adata_ko,
    spatial_key="spatial",
    n_top_genes=3000,
    target_sum=10000.0,
    min_gene_total_counts=20,
    exclude_hvg_genes=None,
    *,
    coordinate_normalization_mode="legacy_float32",
):
    coordinate_dtype = _coordinate_normalization_dtype(coordinate_normalization_mode)
    adata_ctrl = _safe_var_names(adata_ctrl)
    adata_ko = _safe_var_names(adata_ko)
    adata_ctrl, adata_ko = intersect_and_reorder(adata_ctrl, adata_ko)
    if spatial_key not in adata_ctrl.obsm or spatial_key not in adata_ko.obsm:
        raise KeyError(f"Both datasets must contain obsm['{spatial_key}'].")
    gene_total = (
        np.asarray(adata_ctrl.X.sum(axis=0)).ravel()
        + np.asarray(adata_ko.X.sum(axis=0)).ravel()
    )
    keep_gene = gene_total >= min_gene_total_counts
    adata_ctrl = adata_ctrl[:, keep_gene].copy()
    adata_ko = adata_ko[:, keep_gene].copy()
    raw_ctrl = adata_ctrl.X.copy()
    raw_ko = adata_ko.X.copy()
    ctrl_pp = library_normalize_log1p(adata_ctrl, target_sum=target_sum)
    ko_pp = library_normalize_log1p(adata_ko, target_sum=target_sum)
    ctrl_pp.obs["slice"] = "control"
    ko_pp.obs["slice"] = "ko"
    joint = ad.concat(
        [ctrl_pp, ko_pp], join="inner", label="slice_joined", keys=["control", "ko"]
    )
    sc.pp.highly_variable_genes(
        joint, n_top_genes=min(n_top_genes, joint.n_vars), flavor="seurat"
    )
    hvg_mask = joint.var["highly_variable"].to_numpy()
    hvg_names = joint.var_names[hvg_mask]
    excluded_hvg_genes = set(map(str, exclude_hvg_genes or []))
    if excluded_hvg_genes:
        hvg_names = hvg_names[~hvg_names.isin(excluded_hvg_genes)]
    if len(hvg_names) == 0:
        raise RuntimeError(
            "No HVGs selected after exclusions. Check counts, exclusions, or lower n_top_genes."
        )
    ctrl_hvg_log = _to_dense(ctrl_pp[:, hvg_names].X).astype(np.float32)
    ko_hvg_log = _to_dense(ko_pp[:, hvg_names].X).astype(np.float32)
    ctrl_hvg_scaled, ko_hvg_scaled, gene_mean, gene_std = zscore_joint(
        ctrl_hvg_log, ko_hvg_log
    )
    hvg_idx_ctrl = pd.Index(adata_ctrl.var_names).get_indexer(hvg_names)
    hvg_idx_ko = pd.Index(adata_ko.var_names).get_indexer(hvg_names)
    ctrl_counts_hvg = _to_dense(
        raw_ctrl[:, hvg_idx_ctrl]
        if sp.issparse(raw_ctrl)
        else raw_ctrl[:, hvg_idx_ctrl]
    ).astype(np.float32)
    ko_counts_hvg = _to_dense(
        raw_ko[:, hvg_idx_ko] if sp.issparse(raw_ko) else raw_ko[:, hvg_idx_ko]
    ).astype(np.float32)
    lib_ctrl = np.clip(ctrl_counts_hvg.sum(axis=1), 1.0, None).astype(np.float32)
    lib_ko = np.clip(ko_counts_hvg.sum(axis=1), 1.0, None).astype(np.float32)
    log_lib_ctrl = np.log(lib_ctrl).astype(np.float32)
    log_lib_ko = np.log(lib_ko).astype(np.float32)
    c1_raw = np.asarray(adata_ctrl.obsm[spatial_key])[:, :2].astype(coordinate_dtype)
    c2_raw = np.asarray(adata_ko.obsm[spatial_key])[:, :2].astype(coordinate_dtype)
    c1_scaled, c2_scaled, coord_min, coord_max = get_joint_scaled_coords(
        c1_raw, c2_raw, coordinate_normalization_mode=coordinate_normalization_mode
    )
    return {
        "adata_ctrl": adata_ctrl,
        "adata_ko": adata_ko,
        "ctrl_hvg_log": ctrl_hvg_log,
        "ko_hvg_log": ko_hvg_log,
        "ctrl_hvg_scaled": ctrl_hvg_scaled.astype(np.float32),
        "ko_hvg_scaled": ko_hvg_scaled.astype(np.float32),
        "ctrl_counts_hvg": ctrl_counts_hvg.astype(np.float32),
        "ko_counts_hvg": ko_counts_hvg.astype(np.float32),
        "log_lib_ctrl": log_lib_ctrl,
        "log_lib_ko": log_lib_ko,
        "coords_ctrl_raw": c1_raw,
        "coords_ko_raw": c2_raw,
        "coords_ctrl_scaled": c1_scaled,
        "coords_ko_scaled": c2_scaled,
        "gene_mean": gene_mean.astype(np.float32),
        "gene_std": gene_std.astype(np.float32),
        "hvg_names": np.array(hvg_names),
        "excluded_hvg_genes": np.array(sorted(excluded_hvg_genes), dtype=str),
        "coord_min": coord_min,
        "coord_max": coord_max,
    }


def build_knn_index(coords: np.ndarray, k: int = 12) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float32)
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(coords)), metric="euclidean").fit(
        coords
    )
    idx = nn.kneighbors(coords, return_distance=False)
    idx = idx[:, 1:] if idx.shape[1] > 1 else idx
    if idx.shape[1] == 0:
        idx = np.repeat(np.arange(len(coords))[:, None], 1, axis=1)
    return idx.astype(np.int64)


class GraphSAGECVAENB(nn.Module):
    """Conditional variational graph encoder with PyG SAGEConv layers."""

    def __init__(
        self, x_dim, hidden=256, z_shared=32, z_ko=16, n_programs=64, use_pyg=True
    ):
        super().__init__()
        self.use_pyg = bool(use_pyg and PYG_AVAILABLE)
        self.cond_embed = nn.Embedding(2, 8)
        self.input_proj = nn.Sequential(
            nn.Linear(x_dim + 2, hidden), nn.LayerNorm(hidden), nn.GELU()
        )
        self.sage1 = SAGEConv(hidden, hidden)
        self.sage2 = SAGEConv(hidden, hidden)
        self.sage3 = SAGEConv(hidden, hidden)
        self.post_gnn = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.mu_shared = nn.Linear(hidden, z_shared)
        self.logvar_shared = nn.Linear(hidden, z_shared)
        self.mu_ko = nn.Linear(hidden, z_ko)
        self.logvar_ko = nn.Linear(hidden, z_ko)
        dec_in = z_shared + z_ko + 2 + 8
        self.decoder_mlp = nn.Sequential(
            nn.Linear(dec_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, n_programs),
        )
        self.W_gene = nn.Parameter(torch.randn(x_dim, n_programs) * 0.02)
        self.b_gene = nn.Parameter(torch.zeros(x_dim))
        self.log_theta = nn.Parameter(torch.zeros(x_dim))
        self.ko_head = nn.Sequential(
            nn.Linear(z_ko, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 1)
        )
        self.shared_adv = nn.Sequential(
            nn.Linear(z_shared, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 1)
        )

    def _heads_from_hidden(self, h):
        return {
            "mu_shared": self.mu_shared(h),
            "logvar_shared": self.logvar_shared(h),
            "mu_ko": self.mu_ko(h),
            "logvar_ko": self.logvar_ko(h),
        }

    def encode_subgraph(self, x, coords, edge_index):
        h = self.input_proj(torch.cat([x, coords], dim=1))
        h1 = self.sage1(h, edge_index)
        h = h + F.gelu(h1)
        h2 = self.sage2(h, edge_index)
        h = h + F.gelu(h2)
        h3 = self.sage3(h, edge_index)
        h = h + F.gelu(h3)
        h = self.post_gnn(h)
        return self._heads_from_hidden(h)

    @staticmethod
    def reparameterize(mu, logvar, sample=True):
        if not sample:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode_batch(self, z_shared, z_ko, coords, cond, log_library):
        e = self.cond_embed(cond.long())
        prog = self.decoder_mlp(torch.cat([z_shared, z_ko, coords, e], dim=1))
        eta = prog @ self.W_gene.T + self.b_gene + log_library[:, None]
        mu = torch.exp(torch.clamp(eta, min=-12.0, max=12.0))
        theta = F.softplus(self.log_theta) + 0.0001
        return {"prog": prog, "mu": mu, "theta": theta, "eta": eta}


def kl_normal(mu, logvar):
    return 0.5 * torch.mean(torch.sum(torch.exp(logvar) + mu**2 - 1.0 - logvar, dim=1))


def nb_negative_log_likelihood(x, mu, theta, eps=1e-08):
    theta = theta[None, :]
    log_theta_mu = torch.log(theta + mu + eps)
    res = (
        torch.lgamma(x + theta)
        - torch.lgamma(theta)
        - torch.lgamma(x + 1.0)
        + theta * (torch.log(theta + eps) - log_theta_mu)
        + x * (torch.log(mu + eps) - log_theta_mu)
    )
    return -torch.mean(torch.sum(res, dim=1))


class GradReverse(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return (-ctx.lambd * grad_output, None)


def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)


def orthogonality_loss(a, b, eps=0.0001):
    a = a - a.mean(0, keepdim=True)
    b = b - b.mean(0, keepdim=True)
    a = a / (a.std(0, keepdim=True) + eps)
    b = b / (b.std(0, keepdim=True) + eps)
    c = a.T @ b / max(1, a.shape[0])
    return (c**2).mean()


def gaussian_mmd(x, y, sigma=2.0, max_points=1024):
    if x.shape[0] > max_points:
        idx = torch.randperm(x.shape[0], device=x.device)[:max_points]
        x = x[idx]
    if y.shape[0] > max_points:
        idx = torch.randperm(y.shape[0], device=x.device)[:max_points]
        y = y[idx]
    xx = torch.cdist(x, x) ** 2
    yy = torch.cdist(y, y) ** 2
    xy = torch.cdist(x, y) ** 2
    Kxx = torch.exp(-xx / (2 * sigma**2))
    Kyy = torch.exp(-yy / (2 * sigma**2))
    Kxy = torch.exp(-xy / (2 * sigma**2))
    return Kxx.mean() + Kyy.mean() - 2 * Kxy.mean()


def build_joint_pyg_data(
    X_ctrl_enc,
    X_ko_enc,
    Y_ctrl_counts,
    Y_ko_counts,
    coords_ctrl,
    coords_ko,
    log_lib_ctrl,
    log_lib_ko,
    k_graph=12,
):
    X = np.vstack([X_ctrl_enc, X_ko_enc]).astype(np.float32)
    Y = np.vstack([Y_ctrl_counts, Y_ko_counts]).astype(np.float32)
    C = np.vstack([coords_ctrl, coords_ko]).astype(np.float32)
    log_lib = np.concatenate([log_lib_ctrl, log_lib_ko]).astype(np.float32)
    cond = np.array([0] * len(X_ctrl_enc) + [1] * len(X_ko_enc), dtype=np.int64)
    slice_id = np.array([0] * len(X_ctrl_enc) + [1] * len(X_ko_enc), dtype=np.int64)
    n1 = len(X_ctrl_enc)
    nbr_ctrl = build_knn_index(coords_ctrl, k=k_graph)
    nbr_ko = build_knn_index(coords_ko, k=k_graph) + n1
    row_ctrl = np.repeat(np.arange(n1), nbr_ctrl.shape[1])
    col_ctrl = nbr_ctrl.reshape(-1)
    n2 = len(X_ko_enc)
    row_ko = np.repeat(np.arange(n2) + n1, nbr_ko.shape[1])
    col_ko = nbr_ko.reshape(-1)
    edge_index = np.vstack(
        [np.concatenate([row_ctrl, row_ko]), np.concatenate([col_ctrl, col_ko])]
    ).astype(np.int64)
    data = PyGData(
        x=torch.tensor(X, dtype=torch.float32),
        y=torch.tensor(Y, dtype=torch.float32),
        coords=torch.tensor(C, dtype=torch.float32),
        log_lib=torch.tensor(log_lib, dtype=torch.float32),
        cond=torch.tensor(cond, dtype=torch.long),
        slice_id=torch.tensor(slice_id, dtype=torch.long),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
    )
    return data


def _cuda_memory_snapshot():
    if DEVICE.type != "cuda" or not torch.cuda.is_available():
        return {
            "cuda_device_name": None,
            "cuda_memory_free_bytes": None,
            "cuda_memory_total_bytes": None,
            "cuda_memory_allocated_bytes": None,
            "cuda_memory_reserved_bytes": None,
            "cuda_memory_peak_allocated_bytes": None,
        }
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    return {
        "cuda_device_name": torch.cuda.get_device_name(DEVICE),
        "cuda_memory_free_bytes": int(free_bytes),
        "cuda_memory_total_bytes": int(total_bytes),
        "cuda_memory_allocated_bytes": int(torch.cuda.memory_allocated(DEVICE)),
        "cuda_memory_reserved_bytes": int(torch.cuda.memory_reserved(DEVICE)),
        "cuda_memory_peak_allocated_bytes": int(
            torch.cuda.max_memory_allocated(DEVICE)
        ),
    }


def _tensor_storage_bytes(data, names):
    total = 0
    for name in names:
        value = getattr(data, name, None)
        if torch.is_tensor(value):
            total += int(value.numel() * value.element_size())
    return total


def _save_checkpoint(path, model, optimizer, scaler, epoch, meta=None):
    ckpt = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "meta": meta or {},
    }
    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()
    torch.save(ckpt, path)


def _maybe_load_checkpoint(path, model, optimizer=None, scaler=None):
    ckpt = torch.load(path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if (
        scaler is not None
        and "scaler_state_dict" in ckpt
        and (ckpt["scaler_state_dict"] is not None)
    ):
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return (int(ckpt.get("epoch", 0)), ckpt.get("meta", {}))


def train_graphsage_cvae_nb_phase2(
    X_ctrl_enc,
    X_ko_enc,
    Y_ctrl_counts,
    Y_ko_counts,
    coords_ctrl,
    coords_ko,
    log_lib_ctrl,
    log_lib_ko,
    n_epochs=60,
    train_batch_size=4096,
    lr=0.001,
    hidden=256,
    z_shared=32,
    z_ko=16,
    n_programs=64,
    k_graph=12,
    use_amp=True,
    save_checkpoints=False,
    checkpoint_dir=None,
    checkpoint_save_final_only=False,
    resume_from=None,
    full_batch_threshold=0,
):
    if not PYG_AVAILABLE:
        _require_pyg_for_phase2()
    data = build_joint_pyg_data(
        X_ctrl_enc,
        X_ko_enc,
        Y_ctrl_counts,
        Y_ko_counts,
        coords_ctrl,
        coords_ko,
        log_lib_ctrl,
        log_lib_ko,
        k_graph=k_graph,
    )
    model = GraphSAGECVAENB(
        x_dim=Y_ctrl_counts.shape[1],
        hidden=hidden,
        z_shared=z_shared,
        z_ko=z_ko,
        n_programs=n_programs,
        use_pyg=True,
    ).to(DEVICE)
    data = data.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and DEVICE.type == "cuda")
    start_epoch = 1
    checkpoint_loaded_epoch = 0
    checkpoint_sha256 = None
    if resume_from is not None and (not os.path.exists(resume_from)):
        raise FileNotFoundError(
            f"Requested ScaleSTKO checkpoint does not exist: {resume_from}"
        )
    if resume_from is not None:
        checkpoint_digest = hashlib.sha256()
        with open(resume_from, "rb") as checkpoint_handle:
            while checkpoint_chunk := checkpoint_handle.read(1024 * 1024):
                checkpoint_digest.update(checkpoint_chunk)
        checkpoint_sha256 = checkpoint_digest.hexdigest()
        last_epoch, _ = _maybe_load_checkpoint(resume_from, model, opt, scaler)
        checkpoint_loaded_epoch = int(last_epoch)
        start_epoch = last_epoch + 1
    if DEVICE.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(DEVICE)
    cuda_memory_before = _cuda_memory_snapshot()
    use_full_batch = DEVICE.type == "cuda" and int(data.num_nodes) <= int(
        full_batch_threshold
    )
    if use_full_batch:
        print(f"Using full-batch GPU GraphSAGE path for {int(data.num_nodes)} nodes.")
        loader = None
    else:
        num_neighbors = [k_graph, k_graph, k_graph]
        loader = NeighborLoader(
            data,
            num_neighbors=num_neighbors,
            batch_size=min(train_batch_size, data.num_nodes),
            input_nodes=None,
            shuffle=True,
        )
    optimizer_steps = 0
    batches_per_epoch = 1 if use_full_batch else len(loader)
    for ep in range(start_epoch, n_epochs + 1):
        model.train()
        running = 0.0
        grl_lambda = min(0.3, ep / max(20, n_epochs))
        beta_kl = min(1.0, ep / max(15, n_epochs))
        batch_iter = (data,) if use_full_batch else loader
        for batch in batch_iter:
            if not use_full_batch:
                batch = batch.to(DEVICE)
            if use_full_batch:
                batch_size_actual = int(batch.num_nodes)
                seed_idx = torch.arange(batch_size_actual, device=DEVICE)
            else:
                batch_size_actual = int(batch.batch_size)
                seed_idx = torch.arange(batch_size_actual, device=DEVICE)
            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
                enabled=use_amp and DEVICE.type == "cuda",
            ):
                enc = model.encode_subgraph(batch.x, batch.coords, batch.edge_index)
                mu_s = enc["mu_shared"][seed_idx]
                lv_s = enc["logvar_shared"][seed_idx]
                mu_k = enc["mu_ko"][seed_idx]
                lv_k = enc["logvar_ko"][seed_idx]
                z_s = model.reparameterize(mu_s, lv_s, sample=True)
                z_k = model.reparameterize(mu_k, lv_k, sample=True)
                dec = model.decode_batch(
                    z_s,
                    z_k,
                    batch.coords[seed_idx],
                    batch.cond[seed_idx],
                    batch.log_lib[seed_idx],
                )
                kl = kl_normal(mu_s, lv_s) + kl_normal(mu_k, lv_k)
                ko_loss = F.binary_cross_entropy_with_logits(
                    model.ko_head(z_k).squeeze(1), batch.cond[seed_idx].float()
                )
                adv_loss = F.binary_cross_entropy_with_logits(
                    model.shared_adv(grad_reverse(z_s, grl_lambda)).squeeze(1),
                    batch.cond[seed_idx].float(),
                )
                ortho = orthogonality_loss(mu_s, mu_k)
                ctl = batch.cond[seed_idx] == 0
                ko = batch.cond[seed_idx] == 1
                if ctl.any() and ko.any():
                    mmd = gaussian_mmd(mu_s[ctl], mu_s[ko], sigma=2.0, max_points=512)
                else:
                    mmd = torch.tensor(0.0, device=DEVICE)
                zko_pen = (
                    (mu_k[ctl] ** 2).mean()
                    if ctl.any()
                    else torch.tensor(0.0, device=DEVICE)
                )
            with torch.autocast(device_type=DEVICE.type, enabled=False):
                recon_loss = nb_negative_log_likelihood(
                    batch.y[seed_idx].float(), dec["mu"].float(), dec["theta"].float()
                )
                loss = (
                    recon_loss
                    + beta_kl * 0.03 * kl.float()
                    + 0.8 * ko_loss.float()
                    + 0.2 * adv_loss.float()
                    + 0.2 * mmd.float()
                    + 0.08 * ortho.float()
                    + 0.1 * zko_pen.float()
                )
            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                opt.step()
            optimizer_steps += 1
            running += float(loss.item())
        print(f"epoch={ep:03d} loss={running / max(1, batches_per_epoch):.4f}")
        if (
            save_checkpoints
            and checkpoint_dir is not None
            and (not checkpoint_save_final_only or ep == n_epochs)
        ):
            os.makedirs(checkpoint_dir, exist_ok=True)
            ckpt_path = os.path.join(checkpoint_dir, f"epoch_{ep:03d}.pt")
            _save_checkpoint(
                ckpt_path,
                model,
                opt,
                scaler if scaler.is_enabled() else None,
                ep,
                meta={"phase": 2},
            )
    mode = "fullbatch" if use_full_batch else "neighborloader"
    train_metadata = {
        "scalestko_variant": f"ScaleSTKO-{mode}",
        "graphsage_mode": mode,
        "full_batch": bool(use_full_batch),
        "full_batch_threshold": int(full_batch_threshold),
        "graph_num_nodes": int(data.num_nodes),
        "graph_num_edges": int(data.edge_index.shape[1]),
        "n_hvg": int(Y_ctrl_counts.shape[1]),
        "k_graph": int(k_graph),
        "train_batch_size": int(train_batch_size),
        "batches_per_epoch": int(batches_per_epoch),
        "n_epochs_requested": int(n_epochs),
        "n_epochs_run": int(max(0, n_epochs - start_epoch + 1)),
        "training_start_epoch": int(start_epoch),
        "checkpoint_loaded_epoch": int(checkpoint_loaded_epoch),
        "resume_from": None if resume_from is None else str(resume_from),
        "checkpoint_sha256": checkpoint_sha256,
        "optimizer_steps": int(optimizer_steps),
        "estimated_full_batch_input_tensor_bytes": int(
            _tensor_storage_bytes(
                data, ["x", "y", "coords", "log_lib", "cond", "slice_id", "edge_index"]
            )
        ),
        "cuda_memory_before": cuda_memory_before,
        "cuda_memory_after": _cuda_memory_snapshot(),
    }
    return (
        model,
        {
            "fallback": False,
            "data": data.cpu(),
            "full_batch": use_full_batch,
            "training_metadata": train_metadata,
        },
    )


def encode_all_phase2(
    model, graph_bundle, X_enc, C, cond_value, infer_batch_size=2048, k_graph=12
):
    if graph_bundle.get("fallback", False):
        _require_pyg_for_phase2()
    data = graph_bundle["data"]
    if graph_bundle.get("full_batch", False):
        data_dev = data.to(DEVICE)
        node_mask = data.cond == int(cond_value)
        input_nodes = node_mask.nonzero(as_tuple=False).view(-1)
        model.eval()
        with torch.no_grad():
            enc = model.encode_subgraph(
                data_dev.x, data_dev.coords, data_dev.edge_index
            )
        idx = input_nodes.to(DEVICE)
        return {
            "mu_shared": enc["mu_shared"][idx].cpu().numpy().astype(np.float32),
            "logvar_shared": enc["logvar_shared"][idx].cpu().numpy().astype(np.float32),
            "mu_ko": enc["mu_ko"][idx].cpu().numpy().astype(np.float32),
            "logvar_ko": enc["logvar_ko"][idx].cpu().numpy().astype(np.float32),
        }
    node_mask = data.cond == int(cond_value)
    input_nodes = node_mask.nonzero(as_tuple=False).view(-1)
    loader = NeighborLoader(
        data,
        num_neighbors=[k_graph, k_graph, k_graph],
        batch_size=min(infer_batch_size, int(input_nodes.numel())),
        input_nodes=input_nodes,
        shuffle=False,
    )
    out_mu_s = np.zeros(
        (int(input_nodes.numel()), model.mu_shared.out_features), dtype=np.float32
    )
    out_lv_s = np.zeros_like(out_mu_s)
    out_mu_k = np.zeros(
        (int(input_nodes.numel()), model.mu_ko.out_features), dtype=np.float32
    )
    out_lv_k = np.zeros_like(out_mu_k)
    global_to_local = {
        int(g): i for i, g in enumerate(input_nodes.cpu().numpy().tolist())
    }
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(DEVICE)
            bs = int(batch.batch_size)
            seed_idx = torch.arange(bs, device=DEVICE)
            enc = model.encode_subgraph(batch.x, batch.coords, batch.edge_index)
            mu_s = enc["mu_shared"][seed_idx].cpu().numpy()
            lv_s = enc["logvar_shared"][seed_idx].cpu().numpy()
            mu_k = enc["mu_ko"][seed_idx].cpu().numpy()
            lv_k = enc["logvar_ko"][seed_idx].cpu().numpy()
            global_ids = batch.n_id[seed_idx].cpu().numpy()
            for j, g in enumerate(global_ids):
                i = global_to_local[int(g)]
                out_mu_s[i] = mu_s[j]
                out_lv_s[i] = lv_s[j]
                out_mu_k[i] = mu_k[j]
                out_lv_k[i] = lv_k[j]
    return {
        "mu_shared": out_mu_s,
        "logvar_shared": out_lv_s,
        "mu_ko": out_mu_k,
        "logvar_ko": out_lv_k,
    }


def pool_superpoints(
    coords, z_shared, z_ko_mag, labels=None, n_super=1200, random_state=SEED
):
    n_super = int(min(max(20, n_super), len(coords)))
    if n_super >= len(coords):
        assign = np.arange(len(coords), dtype=int)
        pooled_coords = coords.copy()
        pooled_z = z_shared.copy()
        pooled_mag = z_ko_mag.copy()
        pooled_labels = labels.copy() if labels is not None else None
    else:
        km = MiniBatchKMeans(
            n_clusters=n_super,
            random_state=random_state,
            batch_size=min(8192, max(256, len(coords))),
        )
        assign = km.fit_predict(coords)
        pooled_coords = np.zeros((n_super, 2), dtype=np.float32)
        pooled_z = np.zeros((n_super, z_shared.shape[1]), dtype=np.float32)
        pooled_mag = np.zeros(n_super, dtype=np.float32)
        pooled_labels = [] if labels is not None else None
        for g in range(n_super):
            m = assign == g
            if not np.any(m):
                center = km.cluster_centers_[g]
                nearest = int(np.argmin(np.sum((coords - center) ** 2, axis=1)))
                pooled_coords[g] = coords[nearest]
                pooled_z[g] = z_shared[nearest]
                pooled_mag[g] = z_ko_mag[nearest]
                if labels is not None:
                    pooled_labels.append(str(labels[nearest]))
                continue
            pooled_coords[g] = coords[m].mean(axis=0)
            pooled_z[g] = z_shared[m].mean(axis=0)
            pooled_mag[g] = z_ko_mag[m].mean()
            if labels is not None:
                mode = pd.Series(labels[m]).dropna().mode()
                pooled_labels.append(str(mode.iloc[0]) if len(mode) else "NA")
        if pooled_labels is not None:
            pooled_labels = np.asarray(pooled_labels, dtype=str)
    return {
        "assign": assign,
        "coords": pooled_coords.astype(np.float32),
        "z_shared": pooled_z.astype(np.float32),
        "z_ko_mag": pooled_mag.astype(np.float32),
        "labels": pooled_labels,
    }


def mutual_nearest_anchors(
    z_ctrl,
    z_ko,
    p_ctrl_mag,
    p_ko_mag,
    coords_ctrl,
    coords_ko,
    labels_ctrl=None,
    labels_ko=None,
    q_keep=0.75,
    max_anchors=1200,
    max_spatial_dist=0.2,
    mutual_k=1,
):
    t1 = np.quantile(p_ctrl_mag, q_keep)
    t2 = np.quantile(p_ko_mag, q_keep)
    keep1 = np.where(p_ctrl_mag <= t1)[0]
    keep2 = np.where(p_ko_mag <= t2)[0]
    groups = []
    if labels_ctrl is None or labels_ko is None:
        groups.append((None, keep1, keep2))
    else:
        common = pd.Index(pd.unique(labels_ctrl)).intersection(
            pd.Index(pd.unique(labels_ko))
        )
        for lab in common:
            idx1 = keep1[np.asarray(labels_ctrl[keep1] == lab)]
            idx2 = keep2[np.asarray(labels_ko[keep2] == lab)]
            if len(idx1) >= 5 and len(idx2) >= 5:
                groups.append((lab, idx1, idx2))
        if len(groups) == 0:
            groups.append((None, keep1, keep2))
    mutual_k = int(mutual_k)
    if mutual_k < 1:
        raise ValueError("mutual_k must be at least 1.")
    candidates = []
    for lab, idx1, idx2 in groups:
        z1 = normalize_rows(z_ctrl[idx1])
        z2 = normalize_rows(z_ko[idx2])
        if mutual_k == 1:
            j_for_i = (
                NearestNeighbors(n_neighbors=1, metric="euclidean")
                .fit(z2)
                .kneighbors(z1, return_distance=False)
                .ravel()
            )
            i_for_j = (
                NearestNeighbors(n_neighbors=1, metric="euclidean")
                .fit(z1)
                .kneighbors(z2, return_distance=False)
                .ravel()
            )
            for i_local, j_local in enumerate(j_for_i):
                if i_for_j[j_local] != i_local:
                    continue
                i = idx1[i_local]
                j = idx2[j_local]
                if (
                    max_spatial_dist is not None
                    and np.linalg.norm(coords_ctrl[i] - coords_ko[j]) > max_spatial_dist
                ):
                    continue
                sim = float(np.dot(z1[i_local], z2[j_local]))
                candidates.append((i, j, sim, lab))
            continue
        k12 = min(mutual_k, len(idx2))
        k21 = min(mutual_k, len(idx1))
        if k12 < 1 or k21 < 1:
            continue
        similarity = np.matmul(z1, z2.T)
        j_for_i = np.argsort(-similarity, axis=1, kind="stable")[:, :k12]
        i_for_j = np.argsort(-similarity.T, axis=1, kind="stable")[:, :k21]
        reverse_sets = [set(row.tolist()) for row in i_for_j]
        for i_local, neighbors in enumerate(j_for_i):
            for j_local in neighbors:
                if i_local not in reverse_sets[int(j_local)]:
                    continue
                i = int(idx1[i_local])
                j = int(idx2[int(j_local)])
                if (
                    max_spatial_dist is not None
                    and np.linalg.norm(coords_ctrl[i] - coords_ko[j]) > max_spatial_dist
                ):
                    continue
                sim = float(similarity[i_local, int(j_local)])
                candidates.append((i, j, sim, lab))
    if mutual_k == 1:
        candidates.sort(key=lambda value: value[2], reverse=True)
    else:
        candidates.sort(
            key=lambda value: (-float(value[2]), int(value[0]), int(value[1]))
        )
    anchors = []
    used_ctrl = set()
    used_ko = set()
    for candidate in candidates:
        ctrl_index, ko_index = (int(candidate[0]), int(candidate[1]))
        if ctrl_index in used_ctrl or ko_index in used_ko:
            continue
        anchors.append(candidate)
        used_ctrl.add(ctrl_index)
        used_ko.add(ko_index)
        if len(anchors) >= int(max_anchors):
            break
    return anchors


def filter_anchor_displacements(anchors, coords_ctrl, coords_ko, keep_percentile=85):
    if len(anchors) <= 5:
        return anchors
    idx_ctrl = np.array([a[0] for a in anchors], dtype=int)
    idx_ko = np.array([a[1] for a in anchors], dtype=int)
    vec = coords_ctrl[idx_ctrl] - coords_ko[idx_ko]
    med = np.median(vec, axis=0)
    dev = np.linalg.norm(vec - med, axis=1)
    thr = np.percentile(dev, keep_percentile)
    keep = dev <= thr
    return [anchors[k] for k in range(len(anchors)) if keep[k]]


def _tps_transformed_normal_cosines(tps, pseudo_landmarks, epsilon=0.0001):
    if pseudo_landmarks.empty:
        return np.asarray([], dtype=np.float64)
    points = pseudo_landmarks[["source_x", "source_y"]].to_numpy(dtype=np.float64)
    source_normals = pseudo_landmarks[["source_normal_x", "source_normal_y"]].to_numpy(
        dtype=np.float64
    )
    target_normals = pseudo_landmarks[["target_normal_x", "target_normal_y"]].to_numpy(
        dtype=np.float64
    )
    epsilon = float(epsilon)
    basis_x = np.asarray([epsilon, 0.0])
    basis_y = np.asarray([0.0, epsilon])
    dx = (tps.transform(points + basis_x) - tps.transform(points - basis_x)) / (
        2.0 * epsilon
    )
    dy = (tps.transform(points + basis_y) - tps.transform(points - basis_y)) / (
        2.0 * epsilon
    )
    cosines = np.full(len(points), np.nan, dtype=np.float64)
    for index in range(len(points)):
        jacobian = np.column_stack([dx[index], dy[index]])
        try:
            transformed = np.linalg.solve(jacobian.T, source_normals[index])
        except np.linalg.LinAlgError:
            continue
        norm = np.linalg.norm(transformed)
        if not np.isfinite(norm) or norm <= 1e-12:
            continue
        transformed /= norm
        cosines[index] = float(np.dot(transformed, target_normals[index]))
    return cosines


def _normalize_slice_coords(coords):
    coords = np.asarray(coords, dtype=np.float64)
    center = np.median(coords, axis=0)
    scale = float(np.max(np.ptp(coords, axis=0)))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return (coords - center) / scale


def select_orientation_aware_anchors(
    anchors,
    coords_ctrl,
    coords_ko,
    orientation_candidates=(0.0, 180.0),
    max_spatial_dist=0.2,
    keep_percentile=85,
):
    """Select a coarse in-plane orientation without using anatomy labels.

    Candidate angles are scored only with latent mutual-nearest-neighbor anchors
    after per-slice centering and isotropic scale normalization. The selected
    orientation is used to apply the spatial gate before the final rigid fit.
    """
    if not anchors:
        return (
            [],
            {
                "rigid_orientation_selected_deg": None,
                "rigid_orientation_candidate_count": 0,
                "rigid_orientation_latent_anchor_count": 0,
                "rigid_orientation_spatial_anchor_count_pre_trim": 0,
                "rigid_orientation_spatial_anchor_count": 0,
                "rigid_orientation_candidate_summary": "",
            },
        )
    candidates = tuple((float(value) for value in orientation_candidates))
    if not candidates:
        raise ValueError("orientation_candidates must contain at least one angle.")
    ctrl_norm = _normalize_slice_coords(coords_ctrl)
    ko_norm = _normalize_slice_coords(coords_ko)
    idx_ctrl = np.asarray([anchor[0] for anchor in anchors], dtype=int)
    idx_ko = np.asarray([anchor[1] for anchor in anchors], dtype=int)
    summaries = []
    best = None
    for angle in candidates:
        theta = np.deg2rad(angle)
        rotation = np.asarray(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
            dtype=np.float64,
        )
        ko_oriented = ko_norm @ rotation.T
        residual = np.linalg.norm(ctrl_norm[idx_ctrl] - ko_oriented[idx_ko], axis=1)
        keep = residual <= float(max_spatial_dist)
        kept_residual = residual[keep]
        if int(keep.sum()) >= 2:
            ctrl_span = np.ptp(ctrl_norm[idx_ctrl[keep]], axis=0)
            ko_span = np.ptp(ko_oriented[idx_ko[keep]], axis=0)
            coverage = float(min(np.prod(ctrl_span), np.prod(ko_span)))
        else:
            coverage = 0.0
        median = float(np.median(kept_residual)) if len(kept_residual) else float("inf")
        p90 = (
            float(np.quantile(kept_residual, 0.9))
            if len(kept_residual)
            else float("inf")
        )
        summary = {
            "angle_deg": float(angle),
            "n_spatial_anchors": int(keep.sum()),
            "coverage": coverage,
            "residual_median": median,
            "residual_p90": p90,
        }
        summaries.append(summary)
        score = (int(keep.sum()), coverage, -median)
        if best is None or score > best[0]:
            best = (score, angle, ko_oriented, residual, keep)
    assert best is not None
    _, selected_angle, _, residual, keep = best
    selected_positions = np.where(keep)[0]
    n_spatial_anchors_pre_trim = int(len(selected_positions))
    if len(selected_positions) > 5:
        threshold = float(
            np.percentile(residual[selected_positions], float(keep_percentile))
        )
        selected_positions = selected_positions[
            residual[selected_positions] <= threshold
        ]
    selected = [anchors[position] for position in selected_positions]
    compact = ";".join(
        (
            f"{row['angle_deg']:g}:{row['n_spatial_anchors']}:{row['coverage']:.6g}:{row['residual_median']:.6g}"
            for row in summaries
        )
    )
    return (
        selected,
        {
            "rigid_orientation_selected_deg": float(selected_angle),
            "rigid_orientation_candidate_count": int(len(candidates)),
            "rigid_orientation_latent_anchor_count": int(len(anchors)),
            "rigid_orientation_spatial_anchor_count_pre_trim": n_spatial_anchors_pre_trim,
            "rigid_orientation_spatial_anchor_count": int(len(selected)),
            "rigid_orientation_candidate_summary": compact,
        },
    )


def _deformation_guard_metrics(coords_before, coords_after, k=12):
    coords_before = np.asarray(coords_before, dtype=np.float64)
    coords_after = np.asarray(coords_after, dtype=np.float64)
    k_eff = min(int(k), len(coords_before) - 1)
    if k_eff < 1:
        return {"knn_jaccard": 1.0, "local_log_distance_distortion_p95": 0.0}
    before_idx = (
        NearestNeighbors(n_neighbors=k_eff + 1)
        .fit(coords_before)
        .kneighbors(coords_before, return_distance=False)[:, 1:]
    )
    after_idx = (
        NearestNeighbors(n_neighbors=k_eff + 1)
        .fit(coords_after)
        .kneighbors(coords_after, return_distance=False)[:, 1:]
    )
    jaccard = []
    for old, new in zip(before_idx, after_idx):
        union = np.union1d(old, new)
        jaccard.append(len(np.intersect1d(old, new)) / max(len(union), 1))
    before_edge = np.linalg.norm(
        coords_before[:, None, :] - coords_before[before_idx], axis=2
    )
    after_edge = np.linalg.norm(
        coords_after[:, None, :] - coords_after[before_idx], axis=2
    )
    valid = (before_edge > 1e-12) & np.isfinite(before_edge) & np.isfinite(after_edge)
    ratio = after_edge[valid] / before_edge[valid]
    if ratio.size and np.median(ratio) > 0:
        ratio = ratio / np.median(ratio)
    distortion = (
        np.abs(np.log(np.clip(ratio, 1e-12, None))) if ratio.size else np.asarray([0.0])
    )
    return {
        "knn_jaccard": float(np.mean(jaccard)),
        "local_log_distance_distortion_p95": float(np.quantile(distortion, 0.95)),
    }


def build_soft_mapping_with_dustbin(
    query_coords,
    ref_coords,
    query_latent,
    ref_latent,
    k_candidates=30,
    alpha=0.5,
    temperature=0.05,
    outlier_lambda=1.5,
    unmapped_thresh=0.5,
):
    nn = NearestNeighbors(
        n_neighbors=min(k_candidates, len(ref_coords)), metric="euclidean"
    ).fit(ref_coords)
    cand_dists, cand_idx = nn.kneighbors(query_coords, return_distance=True)
    target_coords = np.zeros_like(query_coords, dtype=np.float32)
    target_latent = np.zeros((len(query_coords), ref_latent.shape[1]), dtype=np.float32)
    entropy = np.zeros(len(query_coords), dtype=np.float32)
    local_consistency = np.zeros(len(query_coords), dtype=np.float32)
    p_unmapped = np.zeros(len(query_coords), dtype=np.float32)
    mapped_mask = np.zeros(len(query_coords), dtype=bool)
    map_w = np.zeros_like(cand_dists, dtype=np.float32)
    qn = normalize_rows(query_latent)
    rn = normalize_rows(ref_latent)
    for i in range(len(query_coords)):
        cand = cand_idx[i]
        coord_d2 = np.sum((ref_coords[cand] - query_coords[i : i + 1]) ** 2, axis=1)
        latent_d2 = np.sum((rn[cand] - qn[i : i + 1]) ** 2, axis=1)
        coord_scale = max(np.quantile(coord_d2, 0.75), 1e-08)
        latent_scale = max(np.quantile(latent_d2, 0.75), 1e-08)
        joint = alpha * (coord_d2 / coord_scale) + (1.0 - alpha) * (
            latent_d2 / latent_scale
        )
        logits = -joint / max(temperature, 1e-06)
        dustbin_logit = -outlier_lambda / max(temperature, 1e-06)
        p = softmax_np(
            np.concatenate([logits, np.array([dustbin_logit], dtype=np.float32)])[
                None, :
            ],
            axis=1,
        ).ravel()
        p_map = p[:-1]
        p_un = p[-1]
        mapped = p_un <= unmapped_thresh
        conditional_w = (
            p_map / max(1e-12, 1.0 - p_un) if mapped else np.zeros_like(p_map)
        )
        target_coords[i] = (
            np.sum(ref_coords[cand] * conditional_w[:, None], axis=0)
            if mapped
            else query_coords[i]
        )
        target_latent[i] = (
            np.sum(ref_latent[cand] * conditional_w[:, None], axis=0) if mapped else 0.0
        )
        entropy[i] = -np.sum(
            np.clip(p_map, 1e-12, None) * np.log(np.clip(p_map, 1e-12, None))
        )
        local_consistency[i] = (
            np.sum(conditional_w * (1.0 - 0.5 * latent_d2)) if mapped else 0.0
        )
        p_unmapped[i] = p_un
        mapped_mask[i] = mapped
        map_w[i, : len(conditional_w)] = conditional_w
    return {
        "cand_idx": cand_idx,
        "cand_dists": cand_dists,
        "map_w": map_w,
        "target_coords": target_coords,
        "target_latent": target_latent,
        "entropy": entropy,
        "local_consistency": local_consistency,
        "p_unmapped": p_unmapped,
        "mapped_mask": mapped_mask,
    }


def bh_qvalues_np(pvalues):
    p = np.asarray(pvalues, dtype=np.float64)
    n = int(p.size)
    if n == 0:
        return np.asarray([], dtype=np.float32)
    order = np.argsort(p, kind="mergesort")
    ranks = np.arange(1, n + 1, dtype=np.float64)
    q_sorted = p[order] * float(n) / ranks
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q = np.empty_like(q_sorted)
    q[order] = q_sorted
    return q.astype(np.float32)


def conformal_pvalues_from_scores(scores, calibration_scores):
    scores = np.asarray(scores, dtype=np.float32)
    calibration_scores = np.sort(np.asarray(calibration_scores, dtype=np.float32))
    m = int(calibration_scores.size)
    if m < 1:
        raise ValueError("Need at least one calibration support score.")
    left = np.searchsorted(calibration_scores, scores, side="left")
    ge_count = m - left
    return ((1.0 + ge_count) / float(m + 1)).astype(np.float32)


def _candidate_distances_absolute(
    query_coords, ref_coords, query_latent, ref_latent, k_candidates=30
):
    query_coords = np.asarray(query_coords, dtype=np.float32)
    ref_coords = np.asarray(ref_coords, dtype=np.float32)
    qn = normalize_rows(np.asarray(query_latent, dtype=np.float32))
    rn = normalize_rows(np.asarray(ref_latent, dtype=np.float32))
    nn = NearestNeighbors(
        n_neighbors=min(int(k_candidates), len(ref_coords)), metric="euclidean"
    ).fit(ref_coords)
    cand_dists, cand_idx = nn.kneighbors(query_coords, return_distance=True)
    spatial_d2 = cand_dists.astype(np.float32) ** 2
    latent_d2 = np.sum((rn[cand_idx] - qn[:, None, :]) ** 2, axis=2).astype(np.float32)
    return {
        "cand_idx": cand_idx.astype(np.int64),
        "cand_dists": cand_dists.astype(np.float32),
        "spatial_d2": spatial_d2,
        "latent_d2": latent_d2,
    }


def _support_scales_from_distances(
    distances, calibration_mask=None, scale_quantile=0.95, eps=1e-08
):
    spatial_min = np.min(np.asarray(distances["spatial_d2"], dtype=np.float64), axis=1)
    latent_min = np.min(np.asarray(distances["latent_d2"], dtype=np.float64), axis=1)
    if calibration_mask is None:
        calibration_mask = np.ones(len(spatial_min), dtype=bool)
    else:
        calibration_mask = np.asarray(calibration_mask, dtype=bool)
    if int(calibration_mask.sum()) < 1:
        calibration_mask = np.ones(len(spatial_min), dtype=bool)
    sx = max(
        float(np.quantile(spatial_min[calibration_mask], float(scale_quantile))),
        float(eps),
    )
    sz = max(
        float(np.quantile(latent_min[calibration_mask], float(scale_quantile))),
        float(eps),
    )
    return (sx, sz)


def _support_scores_and_weights_from_distances(
    distances, scale_spatial, scale_latent, alpha=0.7, tau=0.5, eps=1e-08
):
    spatial_d2 = np.asarray(distances["spatial_d2"], dtype=np.float64)
    latent_d2 = np.asarray(distances["latent_d2"], dtype=np.float64)
    sx = max(float(scale_spatial), float(eps))
    sz = max(float(scale_latent), float(eps))
    temp = max(float(tau), float(eps))
    a = float(alpha)
    cost = a * (spatial_d2 / sx) + (1.0 - a) * (latent_d2 / sz)
    logits = -cost / temp
    max_logits = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    denom = np.clip(exp_logits.sum(axis=1, keepdims=True), float(eps), None)
    weights = exp_logits / denom
    log_mean_exp = max_logits[:, 0] + np.log(np.mean(exp_logits, axis=1) + float(eps))
    support_score = -temp * log_mean_exp
    entropy = -np.sum(
        np.clip(weights, float(eps), None) * np.log(np.clip(weights, float(eps), None)),
        axis=1,
    )
    local_consistency = np.sum(weights * (1.0 - 0.5 * latent_d2), axis=1)
    return {
        "cost": cost.astype(np.float32),
        "map_w": weights.astype(np.float32),
        "support_score": support_score.astype(np.float32),
        "support_spatial_min": (np.min(spatial_d2, axis=1) / sx).astype(np.float32),
        "support_latent_min": (np.min(latent_d2, axis=1) / sz).astype(np.float32),
        "entropy": entropy.astype(np.float32),
        "local_consistency": local_consistency.astype(np.float32),
    }


def _reweight_support_candidates_for_sampling(pair_candidates, tau, eps=1e-08):
    """Reweight an existing support candidate set without changing support calls."""
    if "cost" not in pair_candidates:
        raise KeyError(
            "pair_candidates must include 'cost' for UQ-only tau reweighting."
        )
    cost = np.asarray(pair_candidates["cost"], dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError("pair_candidates['cost'] must be a 2D array.")
    temp = max(float(tau), float(eps))
    logits = -cost / temp
    max_logits = np.max(logits, axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    denom = np.clip(exp_logits.sum(axis=1, keepdims=True), float(eps), None)
    weights = exp_logits / denom
    entropy = -np.sum(
        np.clip(weights, float(eps), None) * np.log(np.clip(weights, float(eps), None)),
        axis=1,
    )
    out = dict(pair_candidates)
    out["map_w"] = weights.astype(np.float32)
    out["entropy"] = entropy.astype(np.float32)
    if "latent_d2" in pair_candidates:
        latent_d2 = np.asarray(pair_candidates["latent_d2"], dtype=np.float64)
        if latent_d2.shape == cost.shape:
            out["local_consistency"] = np.sum(
                weights * (1.0 - 0.5 * latent_d2), axis=1
            ).astype(np.float32)
    out["sampling_tau"] = float(tau)
    return out


def build_support_mapping_absolute(
    query_coords,
    ref_coords,
    query_latent,
    ref_latent,
    k_candidates=30,
    alpha=0.7,
    tau=0.5,
    scale_quantile=0.95,
    calibration_mask=None,
    calibration_scores=None,
    fdr_alpha=0.1,
    scale_spatial=None,
    scale_latent=None,
):
    distances = _candidate_distances_absolute(
        query_coords=query_coords,
        ref_coords=ref_coords,
        query_latent=query_latent,
        ref_latent=ref_latent,
        k_candidates=k_candidates,
    )
    if scale_spatial is None or scale_latent is None:
        scale_spatial, scale_latent = _support_scales_from_distances(
            distances, calibration_mask=calibration_mask, scale_quantile=scale_quantile
        )
    score_parts = _support_scores_and_weights_from_distances(
        distances,
        scale_spatial=scale_spatial,
        scale_latent=scale_latent,
        alpha=alpha,
        tau=tau,
    )
    cand_idx = np.asarray(distances["cand_idx"], dtype=np.int64)
    map_w = np.asarray(score_parts["map_w"], dtype=np.float32)
    target_coords = np.sum(
        np.asarray(ref_coords, dtype=np.float32)[cand_idx] * map_w[:, :, None], axis=1
    )
    target_latent = np.sum(
        np.asarray(ref_latent, dtype=np.float32)[cand_idx] * map_w[:, :, None], axis=1
    )
    support_score = np.asarray(score_parts["support_score"], dtype=np.float32)
    if calibration_scores is None:
        if calibration_mask is None:
            calibration_mask = np.ones(len(support_score), dtype=bool)
        calibration_mask = np.asarray(calibration_mask, dtype=bool)
        if int(calibration_mask.sum()) < 1:
            calibration_mask = np.ones(len(support_score), dtype=bool)
        calibration_scores = support_score[calibration_mask]
    support_pvalue = conformal_pvalues_from_scores(support_score, calibration_scores)
    support_qvalue = bh_qvalues_np(support_pvalue)
    mapped_mask = support_qvalue > float(fdr_alpha)
    return {
        "cand_idx": cand_idx,
        "cand_dists": distances["cand_dists"],
        "cost": score_parts["cost"],
        "spatial_d2": distances["spatial_d2"].astype(np.float32),
        "latent_d2": distances["latent_d2"].astype(np.float32),
        "map_w": map_w,
        "target_coords": target_coords.astype(np.float32),
        "target_latent": target_latent.astype(np.float32),
        "entropy": score_parts["entropy"],
        "local_consistency": score_parts["local_consistency"],
        "support_score": support_score,
        "support_spatial_min": score_parts["support_spatial_min"],
        "support_latent_min": score_parts["support_latent_min"],
        "support_pvalue": support_pvalue,
        "support_qvalue": support_qvalue,
        "unmapped_qvalue": support_qvalue,
        "unmapped_called_fdr10": (support_qvalue <= float(fdr_alpha)).astype(bool),
        "mapped_mask": mapped_mask.astype(bool),
        "mapped_mask_conformal": mapped_mask.astype(bool),
        "p_unmapped": (1.0 - support_pvalue).astype(np.float32),
        "scale_spatial": float(scale_spatial),
        "scale_latent": float(scale_latent),
        "calibration_n": int(len(calibration_scores)),
    }


def _minimum_tps_points(min_tps_points, n_pool):
    if min_tps_points is None:
        return max(30, int(math.ceil(0.03 * int(n_pool))))
    return max(5, int(min_tps_points))


def choose_tps_points_conformal(
    pool_support,
    ko_pool_rigid,
    anchor_indices=None,
    tps_fdr_alpha=0.1,
    anchor_keep_percentile=85,
    min_tps_points=None,
):
    q = np.asarray(pool_support["support_qvalue"], dtype=np.float64)
    target = np.asarray(pool_support["target_coords"], dtype=np.float64)
    n_pool = int(len(q))
    min_points = _minimum_tps_points(min_tps_points, n_pool)
    finite = np.isfinite(q) & np.all(np.isfinite(target), axis=1)
    thresholds = [float(tps_fdr_alpha)]
    if float(tps_fdr_alpha) > 0.05:
        thresholds.append(0.05)
    thresholds.append(0.0)
    selected = np.asarray([], dtype=int)
    fallback = "none"
    gate_threshold_used = thresholds[0]
    for threshold in thresholds:
        selected = np.where(finite & (q > threshold))[0]
        gate_threshold_used = threshold
        if len(selected) >= min_points:
            break
    if len(selected) < min_points:
        order = np.argsort(-np.where(finite, q, -np.inf), kind="mergesort")
        selected = order[np.isfinite(q[order])][: min(min_points, int(finite.sum()))]
        fallback = "top_qvalue"
    if len(selected) < 5 and anchor_indices is not None:
        selected = np.asarray(anchor_indices, dtype=int)
        fallback = "filtered_anchors"
    if len(selected) < 5:
        raise RuntimeError("Too few pooled conformal support points for TPS.")
    vec = target[selected] - np.asarray(ko_pool_rigid, dtype=np.float64)[selected]
    median_vec = np.median(vec, axis=0)
    dev = np.linalg.norm(vec - median_vec, axis=1)
    thr = float(np.percentile(dev, float(anchor_keep_percentile))) if len(dev) else 0.0
    trimmed = selected[dev <= thr] if len(dev) else selected
    if len(trimmed) >= max(5, min_points):
        selected = trimmed
    else:
        fallback = fallback if fallback != "none" else "trim_reverted"
    chosen_mask = np.zeros(n_pool, dtype=bool)
    chosen_mask[selected] = True
    return (
        selected.astype(int),
        {
            "tps_selection_method": "conformal_qvalue_gate",
            "tps_gate_threshold": float(tps_fdr_alpha),
            "tps_gate_threshold_used": float(gate_threshold_used),
            "n_pool_points": int(n_pool),
            "min_tps_points": int(min_points),
            "n_gate_points": int(np.sum(finite & (q > float(tps_fdr_alpha)))),
            "n_tps_fit_spots": int(len(selected)),
            "tps_fit_fraction": float(len(selected) / max(n_pool, 1)),
            "tps_displacement_trim_percentile": float(anchor_keep_percentile),
            "tps_displacement_trim_threshold": float(thr),
            "tps_fallback": fallback,
            "chosen_for_tps": chosen_mask,
        },
    )


def summarize_tps_calibration_tile_coverage(ko_pool_rigid, chosen_support_indices):
    """Summarize whole-tissue spatial coverage of pre-cap TPS support.

    The complete rigid moving pool defines the bounding box, grid resolution,
    and occupied-tile denominator.  Chosen support is evaluated on that frozen
    grid before any TPS landmark cap is applied.
    """
    coords = np.asarray(ko_pool_rigid, dtype=np.float64)
    chosen = np.asarray(chosen_support_indices, dtype=int).reshape(-1)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError("ko_pool_rigid must be a two-dimensional coordinate array.")
    if not np.all(np.isfinite(coords[:, :2])):
        raise ValueError("ko_pool_rigid contains non-finite spatial coordinates.")
    if chosen.size and (int(chosen.min()) < 0 or int(chosen.max()) >= len(coords)):
        raise IndexError(
            "chosen_support_indices contains an index outside ko_pool_rigid."
        )
    n_pool = int(len(coords))
    if n_pool == 0:
        grid_side = 0
        occupied_tiles = 0
        supported_tiles = 0
        coverage_fraction = 0.0
    else:
        grid_side = int(max(1, math.ceil(math.sqrt(min(n_pool, 400)))))
        points = coords[:, :2]
        coord_min = np.min(points, axis=0)
        coord_span = np.ptp(points, axis=0)
        unit = (points - coord_min) / np.where(coord_span > 0.0, coord_span, 1.0)
        tiles = np.floor(unit * grid_side).astype(int)
        tiles = np.clip(tiles, 0, grid_side - 1)
        tile_ids = tiles[:, 0] * grid_side + tiles[:, 1]
        occupied_ids = np.unique(tile_ids)
        supported_ids = (
            np.unique(tile_ids[chosen]) if chosen.size else np.asarray([], dtype=int)
        )
        occupied_tiles = int(len(occupied_ids))
        supported_tiles = int(len(supported_ids))
        coverage_fraction = float(supported_tiles / max(occupied_tiles, 1))
    return {
        "tps_calibration_tile_grid": f"{grid_side}x{grid_side}",
        "tps_calibration_tile_grid_side": int(grid_side),
        "tps_calibration_total_grid_tiles": int(grid_side**2),
        "tps_calibration_occupied_tiles": int(occupied_tiles),
        "tps_calibration_supported_tiles": int(supported_tiles),
        "tps_calibration_tile_coverage_fraction": float(coverage_fraction),
    }


def select_spatially_uniform_tps_landmarks(
    chosen_indices, query_coords, max_tps_landmarks=None
):
    """Optionally cap TPS controls with deterministic query-space coverage.

    The candidate set is the already selected TPS support.  Selection uses only
    query coordinates: no labels, condition values, target coordinates, or
    expression-derived scores enter the farthest-point traversal.  With a
    ``None`` cap (the default) the input indices and their order are returned
    unchanged so legacy fits remain bit-for-bit on the same control set.
    """
    chosen = np.asarray(chosen_indices, dtype=int).reshape(-1)
    coords = np.asarray(query_coords, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] < 2:
        raise ValueError("query_coords must be a two-dimensional coordinate array.")
    if chosen.size and (int(chosen.min()) < 0 or int(chosen.max()) >= len(coords)):
        raise IndexError("chosen_indices contains an index outside query_coords.")
    if max_tps_landmarks is None:
        cap = None
    else:
        cap = int(max_tps_landmarks)
        if cap < 5:
            raise ValueError("max_tps_landmarks must be None or at least 5.")
    n_pre = int(len(chosen))
    cap_binding = bool(cap is not None and n_pre > cap)
    if not cap_binding:
        selected = chosen.copy()
        selected_positions = np.arange(n_pre, dtype=int)
        method = "all_chosen_support_points"
    else:
        order = np.argsort(chosen, kind="mergesort")
        ordered_indices = chosen[order]
        points = coords[ordered_indices, :2]
        center = np.mean(points, axis=0, keepdims=True)
        scale = float(np.max(np.ptp(points, axis=0)))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        points_normalized = (points - center) / scale
        distance_to_center = np.sum(points_normalized**2, axis=1)
        first = int(np.argmax(distance_to_center))
        fps_positions = np.empty(cap, dtype=int)
        fps_positions[0] = first
        min_distance_sq = np.sum(
            (points_normalized - points_normalized[first]) ** 2, axis=1
        )
        min_distance_sq[first] = -np.inf
        for position in range(1, cap):
            next_position = int(np.argmax(min_distance_sq))
            fps_positions[position] = next_position
            distance_sq = np.sum(
                (points_normalized - points_normalized[next_position]) ** 2, axis=1
            )
            min_distance_sq = np.minimum(min_distance_sq, distance_sq)
            min_distance_sq[fps_positions[: position + 1]] = -np.inf
        selected = ordered_indices[fps_positions]
        selected_positions = order[fps_positions]
        method = "deterministic_farthest_point_query_geometry"
    n_post = int(len(selected))
    if n_pre == 0 or n_post == 0:
        tile_grid_side = 0
        tile_coverage = None
        distance_p50 = None
        distance_p95 = None
        distance_max = None
    elif not cap_binding:
        tile_grid_side = int(max(1, math.ceil(math.sqrt(n_post))))
        tile_coverage = 1.0
        distance_p50 = 0.0
        distance_p95 = 0.0
        distance_max = 0.0
    else:
        candidate_points = coords[chosen, :2]
        landmark_points = coords[selected, :2]
        scale = float(np.max(np.ptp(candidate_points, axis=0)))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        nearest_distance = (
            NearestNeighbors(n_neighbors=1)
            .fit(landmark_points / scale)
            .kneighbors(candidate_points / scale, return_distance=True)[0]
            .ravel()
        )
        distance_p50 = float(np.quantile(nearest_distance, 0.5))
        distance_p95 = float(np.quantile(nearest_distance, 0.95))
        distance_max = float(np.max(nearest_distance))
        tile_grid_side = int(max(1, math.ceil(math.sqrt(n_post))))
        coord_min = np.min(candidate_points, axis=0)
        coord_span = np.ptp(candidate_points, axis=0)
        unit = (candidate_points - coord_min) / np.where(
            coord_span > 0.0, coord_span, 1.0
        )
        tiles = np.floor(unit * tile_grid_side).astype(int)
        tiles = np.clip(tiles, 0, tile_grid_side - 1)
        landmark_tiles = tiles[selected_positions]
        candidate_tile_count = int(len(np.unique(tiles, axis=0)))
        landmark_tile_count = int(len(np.unique(landmark_tiles, axis=0)))
        tile_coverage = float(landmark_tile_count / max(candidate_tile_count, 1))
    metadata = {
        "max_tps_landmarks": cap,
        "tps_landmark_cap_enabled": bool(cap is not None),
        "tps_landmark_cap_binding": cap_binding,
        "tps_landmark_selection_method": method,
        "n_tps_landmarks_pre_cap": n_pre,
        "n_tps_landmarks_post_cap": n_post,
        "tps_landmark_tile_grid_side": int(tile_grid_side),
        "tps_landmark_tile_coverage_fraction": tile_coverage,
        "tps_landmark_covering_distance_p50": distance_p50,
        "tps_landmark_covering_distance_p95": distance_p95,
        "tps_landmark_covering_distance_max": distance_max,
    }
    return (selected.astype(int), metadata)


class Phase2ScaleSTKOToolkit:

    def __init__(
        self,
        spatial_key="spatial",
        n_top_genes=3000,
        target_sum=10000.0,
        n_epochs=60,
        train_batch_size=4096,
        infer_batch_size=1024,
        hidden=256,
        z_shared=32,
        z_ko=16,
        n_programs=64,
        k_graph=12,
        pool_super_ctrl=1200,
        pool_super_ko=1200,
        max_anchors=1200,
        anchor_mutual_k=1,
        max_spatial_dist=0.2,
        anchor_keep_percentile=85,
        tps_ridge=0.001,
        soft_k_candidates=30,
        soft_alpha=0.5,
        soft_temperature=0.05,
        soft_outlier_lambda=1.5,
        unmapped_thresh=0.5,
        q_keep=0.75,
        use_amp=True,
        support_alpha=0.7,
        support_tau=0.5,
        support_scale_quantile=0.95,
        tps_fdr_alpha=0.1,
        unmapped_fdr_alpha=0.1,
        min_tps_points=None,
        rigid_orientation_candidates=None,
        min_tps_calibration_anchors=0,
        tps_guard_knn_jaccard_min=None,
        tps_guard_local_logdist_p95_max=None,
        exclude_hvg_genes=None,
        max_tps_landmarks=None,
        min_tps_calibration_tile_coverage=0.0,
        seed=SEED,
        *,
        tps_rho=None,
        coordinate_normalization_mode="legacy_float32",
    ):
        _coordinate_normalization_dtype(coordinate_normalization_mode)
        self.coordinate_normalization_mode = coordinate_normalization_mode
        self.seed = int(seed)
        set_scalestko_seed(self.seed)
        self.spatial_key = spatial_key
        self.n_top_genes = n_top_genes
        self.target_sum = target_sum
        self.n_epochs = n_epochs
        self.train_batch_size = train_batch_size
        self.infer_batch_size = infer_batch_size
        self.hidden = hidden
        self.z_shared = z_shared
        self.z_ko = z_ko
        self.n_programs = n_programs
        self.k_graph = k_graph
        self.pool_super_ctrl = pool_super_ctrl
        self.pool_super_ko = pool_super_ko
        self.max_anchors = max_anchors
        self.anchor_mutual_k = int(anchor_mutual_k)
        if self.anchor_mutual_k < 1:
            raise ValueError("anchor_mutual_k must be at least 1.")
        self.max_spatial_dist = max_spatial_dist
        self.anchor_keep_percentile = anchor_keep_percentile
        if isinstance(self.anchor_keep_percentile, bool):
            raise ValueError("rigid_anchor_keep_percentile cannot be boolean.")
        self.rigid_anchor_keep_percentile_requested = None
        if (
            not np.isfinite(self.anchor_keep_percentile)
            or not 0.0 <= self.anchor_keep_percentile <= 100.0
        ):
            raise ValueError(
                "rigid_anchor_keep_percentile must be finite and between 0 and 100."
            )
        penalty_arguments = ThinPlateSpline2D.resolve_penalty(
            3, ridge=tps_ridge, rho=tps_rho
        )
        self.tps_ridge = penalty_arguments["ridge_argument"]
        self.tps_rho = penalty_arguments["rho_argument"]
        self.soft_k_candidates = soft_k_candidates
        self.soft_alpha = soft_alpha
        self.soft_temperature = soft_temperature
        self.soft_outlier_lambda = soft_outlier_lambda
        self.unmapped_thresh = unmapped_thresh
        self.q_keep = q_keep
        self.use_amp = use_amp
        self.support_alpha = float(support_alpha)
        self.support_tau = float(support_tau)
        self.support_scale_quantile = float(support_scale_quantile)
        self.tps_fdr_alpha = float(tps_fdr_alpha)
        self.unmapped_fdr_alpha = float(unmapped_fdr_alpha)
        self.min_tps_points = min_tps_points
        self.rigid_orientation_candidates = (
            None
            if rigid_orientation_candidates is None
            else tuple((float(value) for value in rigid_orientation_candidates))
        )
        self.min_tps_calibration_anchors = int(min_tps_calibration_anchors or 0)
        self.tps_guard_knn_jaccard_min = (
            None
            if tps_guard_knn_jaccard_min is None
            else float(tps_guard_knn_jaccard_min)
        )
        self.tps_guard_local_logdist_p95_max = (
            None
            if tps_guard_local_logdist_p95_max is None
            else float(tps_guard_local_logdist_p95_max)
        )
        self.exclude_hvg_genes = tuple(map(str, exclude_hvg_genes or []))
        if max_tps_landmarks is None:
            self.max_tps_landmarks = None
        else:
            self.max_tps_landmarks = int(max_tps_landmarks)
            if self.max_tps_landmarks < 5:
                raise ValueError("max_tps_landmarks must be None or at least 5.")
        self.min_tps_calibration_tile_coverage = float(
            min_tps_calibration_tile_coverage or 0.0
        )
        if (
            not np.isfinite(self.min_tps_calibration_tile_coverage)
            or not 0.0 <= self.min_tps_calibration_tile_coverage <= 1.0
        ):
            raise ValueError(
                "min_tps_calibration_tile_coverage must be between 0 and 1."
            )
        self.prep = None
        self.model = None
        self.results = {}
        self.mapping = {}
        self.superpoints = {}
        self.anchors = None
        self.graphsage_training = {}
        self.boundary_pseudo_landmarks_frame = pd.DataFrame()
        self.boundary_density_summary = pd.DataFrame()
        self.tps_landmarks_frame = pd.DataFrame()
        self.paired_alignment_branches = {}
        self._last_rigid_anchor_bundle = None

    def _fit_thin_plate_spline(self, source, target, *, weights=None):
        """Fit every ScaleSTKO TPS path through the same penalty resolver."""
        return ThinPlateSpline2D.fit(
            source, target, ridge=self.tps_ridge, weights=weights, rho=self.tps_rho
        )

    def _resolve_deformation_landmark_budgets(self, boundary_landmark_count):
        """Return total and expression landmark budgets without changing legacy semantics."""
        total_budget = self.max_tps_landmarks
        expression_budget = self.max_tps_landmarks
        return (total_budget, expression_budget)

    def _build_legacy_ko_to_ctrl_mapping(
        self, coords_ko_aligned, coords_ctrl_ref, k_candidates=None
    ):
        mapping = build_soft_mapping_with_dustbin(
            query_coords=coords_ko_aligned,
            ref_coords=coords_ctrl_ref,
            query_latent=self.results["z_ko_shared"],
            ref_latent=self.results["z_ctrl_shared"],
            k_candidates=int(k_candidates or self.soft_k_candidates),
            alpha=self.soft_alpha,
            temperature=self.soft_temperature,
            outlier_lambda=self.soft_outlier_lambda,
            unmapped_thresh=self.unmapped_thresh,
        )
        mapping["unmapped_method"] = "legacy_dustbin"
        mapping["unmapped_score_kind"] = "legacy_dustbin_probability"
        mapping["unmapped_call_kind"] = "legacy_threshold"
        mapping["candidate_weight_source"] = "build_soft_mapping_with_dustbin.map_w"
        return mapping

    def _build_ko_to_ctrl_mapping_for_current_unmapped_method(
        self,
        coords_ko_aligned,
        coords_ctrl_ref,
        k_candidates=None,
        calibration_mask=None,
        calibration_scores=None,
        scale_spatial=None,
        scale_latent=None,
        legacy_mapping=None,
    ):
        calibrator = (
            self.mapping.get("spot_support_calibrator", {})
            if isinstance(self.mapping, dict)
            else {}
        )
        if calibration_scores is None:
            calibration_scores = calibrator.get("calibration_scores")
        if scale_spatial is None:
            scale_spatial = calibrator.get("scale_spatial")
        if scale_latent is None:
            scale_latent = calibrator.get("scale_latent")
        mapping = build_support_mapping_absolute(
            query_coords=coords_ko_aligned,
            ref_coords=coords_ctrl_ref,
            query_latent=self.results["z_ko_shared"],
            ref_latent=self.results["z_ctrl_shared"],
            k_candidates=int(k_candidates or self.soft_k_candidates),
            alpha=self.support_alpha,
            tau=self.support_tau,
            scale_quantile=self.support_scale_quantile,
            calibration_mask=calibration_mask,
            calibration_scores=calibration_scores,
            fdr_alpha=self.unmapped_fdr_alpha,
            scale_spatial=scale_spatial,
            scale_latent=scale_latent,
        )
        mapping["unmapped_method"] = "conformal_support_qvalue"
        mapping["unmapped_score_kind"] = "compat_1_minus_support_pvalue"
        mapping["unmapped_call_kind"] = "support_qvalue_fdr"
        mapping["candidate_weight_source"] = "build_support_mapping_absolute.map_w"
        if legacy_mapping is not None:
            mapping["legacy_p_unmapped"] = np.asarray(
                legacy_mapping["p_unmapped"], dtype=np.float32
            )
            mapping["legacy_mapped_mask"] = np.asarray(
                legacy_mapping["mapped_mask"], dtype=bool
            )
        return mapping

    @staticmethod
    def _append_optional_mapping_samples(mapping, sample_store):
        optional_keys = [
            "support_score",
            "support_pvalue",
            "unmapped_qvalue",
            "unmapped_called_fdr10",
        ]
        for key in optional_keys:
            if key in mapping:
                sample_store[key].append(np.asarray(mapping[key], dtype=np.float32))

    @staticmethod
    def _add_optional_mapping_sample_summaries(
        uq, sample_store, n_replicates, store_samples=False
    ):
        for key, samples in sample_store.items():
            if len(samples) != int(n_replicates):
                continue
            stack = np.stack(samples, axis=0).astype(np.float32)
            if key == "unmapped_called_fdr10":
                uq["unmapped_call_frequency"] = stack.mean(axis=0).astype(np.float32)
            else:
                uq[f"{key}_mean"] = stack.mean(axis=0).astype(np.float32)
                uq[f"{key}_q05"] = _safe_quantile(
                    stack, 0.05, axis=0, default=0.0
                ).astype(np.float32)
                uq[f"{key}_q95"] = _safe_quantile(
                    stack, 0.95, axis=0, default=0.0
                ).astype(np.float32)
            if store_samples:
                uq[f"{key}_samples"] = stack

    def fit(self, ctrl: ad.AnnData, ko: ad.AnnData):
        self.prep = preprocess_for_scalestko(
            ctrl,
            ko,
            spatial_key=self.spatial_key,
            n_top_genes=self.n_top_genes,
            target_sum=self.target_sum,
            exclude_hvg_genes=self.exclude_hvg_genes,
            coordinate_normalization_mode=self.coordinate_normalization_mode,
        )
        self.model, graph_bundle = train_graphsage_cvae_nb_phase2(
            X_ctrl_enc=self.prep["ctrl_hvg_scaled"],
            X_ko_enc=self.prep["ko_hvg_scaled"],
            Y_ctrl_counts=self.prep["ctrl_counts_hvg"],
            Y_ko_counts=self.prep["ko_counts_hvg"],
            coords_ctrl=self.prep["coords_ctrl_scaled"],
            coords_ko=self.prep["coords_ko_scaled"],
            log_lib_ctrl=self.prep["log_lib_ctrl"],
            log_lib_ko=self.prep["log_lib_ko"],
            n_epochs=self.n_epochs,
            train_batch_size=self.train_batch_size,
            hidden=self.hidden,
            z_shared=self.z_shared,
            z_ko=self.z_ko,
            n_programs=self.n_programs,
            k_graph=self.k_graph,
            use_amp=self.use_amp,
            save_checkpoints=False,
            checkpoint_dir=None,
            checkpoint_save_final_only=False,
            resume_from=None,
            full_batch_threshold=0,
        )
        self.graphsage_training = dict(graph_bundle.get("training_metadata", {}))
        self.graphsage_training["infer_batch_size"] = int(self.infer_batch_size)
        fixed_inference_rng = bool(False)
        self.graphsage_training["inference_rng_reset"] = fixed_inference_rng
        self.graphsage_training["control_inference_seed"] = (
            int(self.seed + 101) if fixed_inference_rng else None
        )
        self.graphsage_training["case_inference_seed"] = (
            int(self.seed + 102) if fixed_inference_rng else None
        )
        if fixed_inference_rng:
            _reset_phase2_inference_rng(self.seed + 101)
        enc_ctrl = encode_all_phase2(
            self.model,
            graph_bundle,
            self.prep["ctrl_hvg_scaled"],
            self.prep["coords_ctrl_scaled"],
            cond_value=0,
            infer_batch_size=self.infer_batch_size,
            k_graph=self.k_graph,
        )
        if fixed_inference_rng:
            _reset_phase2_inference_rng(self.seed + 102)
        enc_ko = encode_all_phase2(
            self.model,
            graph_bundle,
            self.prep["ko_hvg_scaled"],
            self.prep["coords_ko_scaled"],
            cond_value=1,
            infer_batch_size=self.infer_batch_size,
            k_graph=self.k_graph,
        )
        self.results.update(
            {
                "enc_ctrl": enc_ctrl,
                "enc_ko": enc_ko,
                "z_ctrl_shared": enc_ctrl["mu_shared"],
                "z_ko_shared": enc_ko["mu_shared"],
                "z_ctrl_ko": enc_ctrl["mu_ko"],
                "z_ko_ko": enc_ko["mu_ko"],
                "z_ctrl_ko_mag": np.linalg.norm(enc_ctrl["mu_ko"], axis=1),
                "z_ko_ko_mag": np.linalg.norm(enc_ko["mu_ko"], axis=1),
            }
        )
        labels_ctrl = None
        labels_ko = None
        self.superpoints["ctrl"] = pool_superpoints(
            self.prep["coords_ctrl_scaled"],
            self.results["z_ctrl_shared"],
            self.results["z_ctrl_ko_mag"],
            labels=labels_ctrl,
            n_super=self.pool_super_ctrl,
            random_state=self.seed,
        )
        self.superpoints["ko"] = pool_superpoints(
            self.prep["coords_ko_scaled"],
            self.results["z_ko_shared"],
            self.results["z_ko_ko_mag"],
            labels=labels_ko,
            n_super=self.pool_super_ko,
            random_state=self.seed,
        )
        return self

    def align(self, *, frozen_anchor_bundle=None):
        align_started = time.perf_counter()
        self.mapping = {}
        self.boundary_pseudo_landmarks_frame = pd.DataFrame()
        self.boundary_density_summary = pd.DataFrame()
        self.tps_landmarks_frame = pd.DataFrame()
        allowed_alignment_methods = {"conformal_tps_gate"}
        if "conformal_tps_gate" not in allowed_alignment_methods:
            raise ValueError(f"Unknown alignment_method={'conformal_tps_gate'!r}.")
        anchor_kwargs = {
            "z_ctrl": self.superpoints["ctrl"]["z_shared"],
            "z_ko": self.superpoints["ko"]["z_shared"],
            "p_ctrl_mag": self.superpoints["ctrl"]["z_ko_mag"],
            "p_ko_mag": self.superpoints["ko"]["z_ko_mag"],
            "coords_ctrl": self.superpoints["ctrl"]["coords"],
            "coords_ko": self.superpoints["ko"]["coords"],
            "labels_ctrl": self.superpoints["ctrl"]["labels"],
            "labels_ko": self.superpoints["ko"]["labels"],
            "q_keep": self.q_keep,
            "max_anchors": self.max_anchors,
            "mutual_k": self.anchor_mutual_k,
        }
        latent_anchor_count_pre_spatial_trim = 0
        orientation_meta = {
            "rigid_orientation_selected_deg": None,
            "rigid_orientation_candidate_count": 0,
            "rigid_orientation_latent_anchor_count": None,
            "rigid_orientation_spatial_anchor_count_pre_trim": None,
            "rigid_orientation_spatial_anchor_count": None,
            "rigid_orientation_candidate_summary": "disabled_legacy_spatial_gate",
        }
        if frozen_anchor_bundle is None:
            if self.rigid_orientation_candidates is None:
                anchors = mutual_nearest_anchors(
                    **anchor_kwargs, max_spatial_dist=self.max_spatial_dist
                )
                latent_anchor_count_pre_spatial_trim = int(len(anchors))
                anchors = filter_anchor_displacements(
                    anchors,
                    coords_ctrl=self.superpoints["ctrl"]["coords"],
                    coords_ko=self.superpoints["ko"]["coords"],
                    keep_percentile=self.anchor_keep_percentile,
                )
            else:
                latent_anchors = mutual_nearest_anchors(
                    **anchor_kwargs, max_spatial_dist=None
                )
                latent_anchor_count_pre_spatial_trim = int(len(latent_anchors))
                anchors, orientation_meta = select_orientation_aware_anchors(
                    latent_anchors,
                    coords_ctrl=self.superpoints["ctrl"]["coords"],
                    coords_ko=self.superpoints["ko"]["coords"],
                    orientation_candidates=self.rigid_orientation_candidates,
                    max_spatial_dist=self.max_spatial_dist,
                    keep_percentile=self.anchor_keep_percentile,
                )
            anchor_source = "latent_mutual"
            geometry_anchor_count = 0
            self._last_rigid_anchor_bundle = {
                "anchors": copy.deepcopy(anchors),
                "latent_anchor_count_pre_spatial_trim": int(
                    latent_anchor_count_pre_spatial_trim
                ),
                "orientation_meta": copy.deepcopy(orientation_meta),
                "anchor_source": str(anchor_source),
                "geometry_anchor_count": int(geometry_anchor_count),
            }
        else:
            required_bundle = {
                "anchors",
                "latent_anchor_count_pre_spatial_trim",
                "orientation_meta",
                "anchor_source",
                "geometry_anchor_count",
            }
            missing_bundle = required_bundle.difference(frozen_anchor_bundle)
            if missing_bundle:
                raise ValueError(
                    "Frozen rigid-anchor bundle is missing: "
                    + ", ".join(sorted(missing_bundle))
                )
            anchors = copy.deepcopy(frozen_anchor_bundle["anchors"])
            latent_anchor_count_pre_spatial_trim = int(
                frozen_anchor_bundle["latent_anchor_count_pre_spatial_trim"]
            )
            orientation_meta = copy.deepcopy(frozen_anchor_bundle["orientation_meta"])
            anchor_source = str(frozen_anchor_bundle["anchor_source"])
            geometry_anchor_count = int(frozen_anchor_bundle["geometry_anchor_count"])
            self._last_rigid_anchor_bundle = copy.deepcopy(frozen_anchor_bundle)
        rigid_weight_info = {
            "ctrl_margin": np.full(len(anchors), np.nan, dtype=np.float64),
            "ko_margin": np.full(len(anchors), np.nan, dtype=np.float64),
            "selected_similarity": np.asarray(
                [float(anchor[2]) for anchor in anchors], dtype=np.float64
            ),
            "ctrl_second_similarity": np.full(len(anchors), np.nan, dtype=np.float64),
            "ko_second_similarity": np.full(len(anchors), np.nan, dtype=np.float64),
            "raw_weight": np.ones(len(anchors), dtype=np.float64),
        }
        rigid_raw_weight = np.asarray(rigid_weight_info["raw_weight"], dtype=np.float64)
        rigid_positive_weight_count = int(np.sum(rigid_raw_weight > 0))
        rigid_weight_sum = float(np.sum(rigid_raw_weight))
        if rigid_raw_weight.size == 0:
            raise InsufficientReciprocalAnchorsError(
                stage="rigid_anchor_weighting",
                observed_n=0,
                required_n=8,
                diagnostics={
                    "rigid_anchor_weight_mode": "uniform",
                    "weight_sum": rigid_weight_sum,
                },
            )
        if (
            not np.all(np.isfinite(rigid_raw_weight))
            or not np.isfinite(rigid_weight_sum)
            or rigid_weight_sum <= 0
        ):
            raise RuntimeError("Rigid anchor weight sum must be finite and positive.")
        rigid_normalized_weight = rigid_raw_weight / rigid_weight_sum
        rigid_weight_ess = float(1.0 / np.sum(np.square(rigid_normalized_weight)))
        if not np.isfinite(rigid_weight_ess):
            raise RuntimeError("Rigid anchor weight ESS must be finite.")
        orientation_meta.update(
            {
                "anchor_source": anchor_source,
                "anchor_mutual_k": int(self.anchor_mutual_k),
                "coarse_geometry_anchor_fallback_enabled": False,
                "coarse_geometry_anchor_count": geometry_anchor_count,
                "coarse_geometry_anchor_max_dist": 0.05,
            }
        )
        insufficient_calibration = bool(
            self.min_tps_calibration_anchors > 0
            and len(anchors) < self.min_tps_calibration_anchors
        )
        preserve_insufficient = bool(False and insufficient_calibration)
        unique_anchor_pairs = {(int(anchor[0]), int(anchor[1])) for anchor in anchors}
        self.last_anchor_attempt_diagnostics = {
            "q_keep": float(self.q_keep),
            "max_spatial_dist": (
                None if self.max_spatial_dist is None else float(self.max_spatial_dist)
            ),
            "anchor_keep_percentile": float(self.anchor_keep_percentile),
            "rigid_anchor_keep_percentile_requested": self.rigid_anchor_keep_percentile_requested,
            "rigid_anchor_keep_percentile_resolved": float(self.anchor_keep_percentile),
            "anchor_mutual_k": int(self.anchor_mutual_k),
            "latent_anchor_count_pre_spatial_displacement_trim": int(
                latent_anchor_count_pre_spatial_trim
            ),
            "post_filter_anchor_count": int(len(anchors)),
            "post_filter_unique_anchor_pair_count": int(len(unique_anchor_pairs)),
            "anchor_source": str(anchor_source),
            "coarse_geometry_anchor_fallback_enabled": bool(False),
            "rigid_anchor_weight_mode": "uniform",
            "rigid_anchor_positive_weight_count": rigid_positive_weight_count,
            "rigid_anchor_weight_ess": rigid_weight_ess,
        }
        if len(unique_anchor_pairs) < 8 and (not preserve_insufficient):
            raise InsufficientReciprocalAnchorsError(
                stage="post_spatial_displacement_filter",
                observed_n=len(unique_anchor_pairs),
                required_n=8,
                diagnostics=self.last_anchor_attempt_diagnostics,
            )
        if len(anchors) < 5 and (not preserve_insufficient):
            raise RuntimeError(
                "Too few pooled anchors left after displacement filtering."
            )
        self.anchors = pd.DataFrame(
            {
                "ctrl_index": [a[0] for a in anchors],
                "ko_index": [a[1] for a in anchors],
                "similarity": [a[2] for a in anchors],
                "label": [a[3] for a in anchors],
                "ctrl_second_similarity": rigid_weight_info["ctrl_second_similarity"],
                "ko_second_similarity": rigid_weight_info["ko_second_similarity"],
                "ctrl_margin": rigid_weight_info["ctrl_margin"],
                "ko_margin": rigid_weight_info["ko_margin"],
                "rigid_weight_raw": rigid_raw_weight,
                "rigid_weight_normalized": rigid_normalized_weight,
            }
        )
        idx_ctrl = self.anchors["ctrl_index"].to_numpy(dtype=int)
        idx_ko = self.anchors["ko_index"].to_numpy(dtype=int)
        if preserve_insufficient:
            R0 = np.eye(2, dtype=np.float32)
            t0 = np.zeros(2, dtype=np.float32)
            R0_uniform = R0.copy()
            t0_uniform = t0.copy()
            rigid_weighted_covariance_rank = 2
        else:
            rigid_source = self.superpoints["ko"]["coords"][idx_ko]
            rigid_target = self.superpoints["ctrl"]["coords"][idx_ctrl]
            R0_uniform, t0_uniform = fit_rigid_transform(rigid_source, rigid_target)
            source_center = np.sum(
                rigid_source * rigid_normalized_weight[:, None], axis=0
            )
            target_center = np.sum(
                rigid_target * rigid_normalized_weight[:, None], axis=0
            )
            weighted_covariance = (rigid_source - source_center).T @ (
                rigid_normalized_weight[:, None] * (rigid_target - target_center)
            )
            rigid_weighted_covariance_rank = int(
                np.linalg.matrix_rank(weighted_covariance)
            )
            if rigid_weighted_covariance_rank != 2:
                raise RuntimeError("Rigid weighted covariance is not rank 2.")
            R0, t0 = fit_rigid_transform(rigid_source, rigid_target, weights=None)
        ko_pool_rigid = apply_rigid_transform(self.superpoints["ko"]["coords"], R0, t0)
        legacy_ko_to_ctrl_pool = build_soft_mapping_with_dustbin(
            query_coords=ko_pool_rigid,
            ref_coords=self.superpoints["ctrl"]["coords"],
            query_latent=self.superpoints["ko"]["z_shared"],
            ref_latent=self.superpoints["ctrl"]["z_shared"],
            k_candidates=self.soft_k_candidates,
            alpha=self.soft_alpha,
            temperature=self.soft_temperature,
            outlier_lambda=self.soft_outlier_lambda,
            unmapped_thresh=self.unmapped_thresh,
        )
        mapped_idx = np.where(legacy_ko_to_ctrl_pool["mapped_mask"])[0]
        if len(mapped_idx) < 5:
            if not preserve_insufficient:
                raise RuntimeError("Too few pooled mapped super-points for TPS.")
            legacy_chosen = np.asarray(idx_ko, dtype=int)
        else:
            vec = (
                legacy_ko_to_ctrl_pool["target_coords"][mapped_idx]
                - ko_pool_rigid[mapped_idx]
            )
            median_vec = np.median(vec, axis=0)
            dev = np.linalg.norm(vec - median_vec, axis=1)
            thr = np.percentile(dev, self.anchor_keep_percentile)
            legacy_chosen = mapped_idx[dev <= thr]
            if len(legacy_chosen) < 5:
                legacy_chosen = mapped_idx
        pool_support = None
        chosen = legacy_chosen
        tps_targets = legacy_ko_to_ctrl_pool["target_coords"]
        tps_allowed = not (
            True
            and self.min_tps_calibration_anchors > 0
            and (len(anchors) < self.min_tps_calibration_anchors)
        )
        tps_meta = {
            "alignment_method": "conformal_tps_gate",
            "tps_selection_method": "legacy_dustbin",
            "n_pool_points": int(len(ko_pool_rigid)),
            "n_tps_fit_spots": int(len(chosen)),
            "tps_fit_fraction": float(len(chosen) / max(len(ko_pool_rigid), 1)),
            "tps_fallback": "none",
        }
        anchor_mask = np.zeros(len(ko_pool_rigid), dtype=bool)
        anchor_mask[idx_ko] = True
        pool_support = build_support_mapping_absolute(
            query_coords=ko_pool_rigid,
            ref_coords=self.superpoints["ctrl"]["coords"],
            query_latent=self.superpoints["ko"]["z_shared"],
            ref_latent=self.superpoints["ctrl"]["z_shared"],
            k_candidates=self.soft_k_candidates,
            alpha=self.support_alpha,
            tau=self.support_tau,
            scale_quantile=self.support_scale_quantile,
            calibration_mask=anchor_mask,
            fdr_alpha=self.tps_fdr_alpha,
        )
        if tps_allowed:
            chosen, tps_meta = choose_tps_points_conformal(
                pool_support=pool_support,
                ko_pool_rigid=ko_pool_rigid,
                anchor_indices=idx_ko,
                tps_fdr_alpha=self.tps_fdr_alpha,
                anchor_keep_percentile=self.anchor_keep_percentile,
                min_tps_points=self.min_tps_points,
            )
            tps_targets = pool_support["target_coords"]
        else:
            chosen = np.asarray(idx_ko, dtype=int)
            tps_targets = ko_pool_rigid.copy()
            preserved_input = False
            tps_meta = {
                "alignment_method": "conformal_tps_gate",
                "tps_selection_method": (
                    "spatial_input_guard" if preserved_input else "oriented_rigid_guard"
                ),
                "n_pool_points": int(len(ko_pool_rigid)),
                "n_gate_points": int(
                    np.sum(
                        np.asarray(pool_support["support_qvalue"])
                        > float(self.tps_fdr_alpha)
                    )
                ),
                "n_tps_fit_spots": 0,
                "tps_fit_fraction": 0.0,
                "tps_fallback": (
                    "spatial_input_insufficient_calibration_anchors"
                    if preserved_input
                    else "oriented_rigid_insufficient_calibration_anchors"
                ),
            }
        chosen_support = np.asarray(chosen, dtype=int)
        calibration_tile_meta = summarize_tps_calibration_tile_coverage(
            ko_pool_rigid=ko_pool_rigid, chosen_support_indices=chosen_support
        )
        occupied_calibration_tiles = int(
            calibration_tile_meta["tps_calibration_occupied_tiles"]
        )
        required_calibration_tiles = int(
            math.ceil(
                self.min_tps_calibration_tile_coverage * occupied_calibration_tiles
            )
        )
        theoretical_max_supported_tiles = int(
            min(len(chosen_support), occupied_calibration_tiles)
        )
        calibration_tile_meta.update(
            {
                "tps_calibration_tile_required_supported_tiles": required_calibration_tiles,
                "tps_calibration_tile_theoretical_max_supported_tiles": theoretical_max_supported_tiles,
                "tps_calibration_tile_theoretical_max_coverage_fraction": float(
                    theoretical_max_supported_tiles / max(occupied_calibration_tiles, 1)
                ),
                "tps_calibration_tile_coverage_support_kind": (
                    "fallback_anchors_insufficient_calibration"
                    if not tps_allowed
                    else "pre_cap_conformal_support"
                ),
            }
        )
        calibration_tile_fraction = float(
            calibration_tile_meta["tps_calibration_tile_coverage_fraction"]
        )
        calibration_tile_passed = bool(
            calibration_tile_fraction >= self.min_tps_calibration_tile_coverage
        )
        calibration_tile_gate_failed = bool(
            tps_allowed and (not calibration_tile_passed)
        )
        preserve_tile_coverage_input = bool(calibration_tile_gate_failed and False)
        if calibration_tile_gate_failed:
            tps_allowed = False
            tps_meta.update(
                {
                    "alignment_method": "conformal_tps_gate",
                    "tps_selection_method": (
                        "spatial_input_guard"
                        if preserve_tile_coverage_input
                        else "oriented_rigid_guard"
                    ),
                    "n_tps_fit_spots": 0,
                    "tps_fit_fraction": 0.0,
                    "tps_fallback": (
                        "spatial_input_insufficient_calibration_tile_coverage"
                        if preserve_tile_coverage_input
                        else "oriented_rigid_insufficient_calibration_tile_coverage"
                    ),
                }
            )
        calibration_tile_meta.update(
            {
                "min_tps_calibration_tile_coverage": float(
                    self.min_tps_calibration_tile_coverage
                ),
                "tps_calibration_tile_coverage_gate_enabled": bool(
                    self.min_tps_calibration_tile_coverage > 0.0
                ),
                "tps_calibration_tile_coverage_passed": calibration_tile_passed,
            }
        )
        tps_meta.update(calibration_tile_meta)
        coords_ko_rigid_all = apply_rigid_transform(
            self.prep["coords_ko_scaled"], R0, t0
        )
        oriented_rigid_digest = hashlib.sha256()
        oriented_rigid_digest.update(
            np.asarray(coords_ko_rigid_all.shape, dtype=np.int64).tobytes()
        )
        oriented_rigid_digest.update(
            np.ascontiguousarray(coords_ko_rigid_all, dtype=np.float64).tobytes()
        )
        tps_meta["oriented_rigid_coordinate_sha256"] = oriented_rigid_digest.hexdigest()
        preserve_boundary_guard_input = False
        boundary_landmark_count = 0
        boundary_meta = {
            "boundary_pseudo_enabled": bool(False),
            "boundary_count_policy": "exact",
            "boundary_requested_landmarks": int(64),
            "boundary_pseudo_guard_passed": True,
            "boundary_pseudo_fallback_reason": "disabled",
        }
        self.boundary_pseudo_landmarks_frame = pd.DataFrame()
        self.boundary_density_summary = pd.DataFrame()
        tps_meta.update(boundary_meta)
        total_landmark_budget, expression_landmark_budget = (
            self._resolve_deformation_landmark_budgets(boundary_landmark_count)
        )
        tps_attempted = None
        coords_ko_tps_attempted = None
        if tps_allowed:
            tps_landmarks, landmark_meta = select_spatially_uniform_tps_landmarks(
                chosen_indices=chosen_support,
                query_coords=ko_pool_rigid,
                max_tps_landmarks=expression_landmark_budget,
            )
            total_fit_landmarks = int(len(tps_landmarks) + boundary_landmark_count)
            tps_meta["n_tps_fit_spots"] = total_fit_landmarks
            tps_meta["tps_fit_fraction"] = float(
                total_fit_landmarks / max(len(ko_pool_rigid), 1)
            )
        else:
            tps_landmarks = np.asarray([], dtype=int)
            _, landmark_meta = select_spatially_uniform_tps_landmarks(
                chosen_indices=tps_landmarks,
                query_coords=ko_pool_rigid,
                max_tps_landmarks=self.max_tps_landmarks,
            )
            landmark_meta["tps_landmark_selection_method"] = "tps_disabled"
        tps_meta.pop("chosen_for_tps", None)
        tps_meta.update(landmark_meta)
        expression_landmarks_pre_cap = int(
            landmark_meta.get("n_tps_landmarks_pre_cap", 0) or 0
        )
        expression_landmarks_post_cap = int(
            landmark_meta.get("n_tps_landmarks_post_cap", 0) or 0
        )
        tps_meta["n_tps_expression_landmarks_pre_cap"] = expression_landmarks_pre_cap
        tps_meta["n_tps_expression_landmarks_post_cap"] = expression_landmarks_post_cap
        tps_meta["n_tps_landmarks_pre_cap"] = int(
            expression_landmarks_pre_cap + boundary_landmark_count
        )
        tps_meta["n_tps_landmarks_post_cap"] = int(
            expression_landmarks_post_cap + boundary_landmark_count
        )
        tps_meta["max_tps_landmarks"] = total_landmark_budget
        tps_meta["tps_landmark_budget_mode"] = "legacy_total"
        tps_meta["tps_total_landmark_budget"] = total_landmark_budget
        tps_meta["tps_expression_landmark_budget"] = expression_landmark_budget
        tps_meta["deformation_expression_landmark_budget"] = expression_landmark_budget
        tps_meta["n_tps_expression_landmarks"] = int(len(tps_landmarks))
        tps_meta["n_tps_boundary_pseudo_landmarks"] = int(boundary_landmark_count)
        tps_meta["tps_expression_landmark_weight"] = 1.0
        tps_meta["tps_boundary_pseudo_landmark_weight"] = float(3.0)
        tps_meta["tps_ridge"] = (
            None if self.tps_ridge is None else float(self.tps_ridge)
        )
        tps_meta["fit_tps_ridge_argument"] = (
            None if self.tps_ridge is None else float(self.tps_ridge)
        )
        tps_meta["fit_tps_rho_argument"] = (
            None if self.tps_rho is None else float(self.tps_rho)
        )
        tps_meta["fit_tps_penalty_mode"] = (
            "n_tps_rho" if self.tps_rho is not None else "raw_tps_ridge"
        )
        tps_meta["tps_pseudo_to_expression_weight_mass_ratio"] = float(
            3.0 * boundary_landmark_count / max(len(tps_landmarks), 1)
        )
        diagonal = "identity"
        penalty = (
            "n_tps_post_cap_times_rho" if self.tps_rho is not None else "raw_tps_ridge"
        )
        tps_meta["weighted_tps_formula"] = f"K_plus_{penalty}_{diagonal}"
        tps_meta["deformation_model"] = "thin_plate_spline"
        chosen_support_mask = np.zeros(len(ko_pool_rigid), dtype=bool)
        chosen_support_mask[chosen_support] = True
        tps_landmark_mask = np.zeros(len(ko_pool_rigid), dtype=bool)
        tps_landmark_mask[tps_landmarks] = True
        if pool_support is not None:
            pool_support["chosen_for_tps_pre_landmark_cap"] = chosen_support_mask.copy()
            pool_support["chosen_for_tps"] = tps_landmark_mask.copy()
        expression_landmarks = pd.DataFrame(
            {
                "source_kind": "expression_support",
                "pool_index": tps_landmarks,
                "label": "",
                "source_x": (
                    ko_pool_rigid[tps_landmarks, 0]
                    if len(tps_landmarks)
                    else np.asarray([], dtype=float)
                ),
                "source_y": (
                    ko_pool_rigid[tps_landmarks, 1]
                    if len(tps_landmarks)
                    else np.asarray([], dtype=float)
                ),
                "target_x": (
                    tps_targets[tps_landmarks, 0]
                    if len(tps_landmarks)
                    else np.asarray([], dtype=float)
                ),
                "target_y": (
                    tps_targets[tps_landmarks, 1]
                    if len(tps_landmarks)
                    else np.asarray([], dtype=float)
                ),
                "weight": np.ones(len(tps_landmarks), dtype=float),
            }
        )
        pseudo_landmarks_for_fit = self.boundary_pseudo_landmarks_frame.copy()
        combined_frames = [expression_landmarks]
        if not pseudo_landmarks_for_fit.empty:
            combined_frames.append(pseudo_landmarks_for_fit)
        self.tps_landmarks_frame = pd.concat(
            combined_frames, ignore_index=True, sort=False
        )
        if tps_allowed:
            tps_source = self.tps_landmarks_frame[["source_x", "source_y"]].to_numpy(
                dtype=np.float64
            )
            tps_target = self.tps_landmarks_frame[["target_x", "target_y"]].to_numpy(
                dtype=np.float64
            )
            tps_weights = self.tps_landmarks_frame["weight"].to_numpy(dtype=np.float64)
            tps_fit_started = time.perf_counter()
            tps = self._fit_thin_plate_spline(tps_source, tps_target)
            if isinstance(tps, ThinPlateSpline2D):
                tps_meta.update(
                    {
                        "fit_tps_applied_parameter": tps.penalty_mode,
                        "fit_tps_effective_lambda": float(tps.effective_lambda),
                        "fit_tps_lambda_formula": (
                            "n_tps_post_cap_times_rho"
                            if tps.rho_argument is not None
                            else "raw_tps_ridge"
                        ),
                        "fit_tps_n_landmarks_applied": int(tps.n_tps_landmarks),
                    }
                )
            tps_meta["tps_fit_runtime_sec"] = float(
                time.perf_counter() - tps_fit_started
            )
            tps_meta["deformation_fit_runtime_sec"] = float(
                tps_meta["tps_fit_runtime_sec"]
            )
            fitted_landmarks = tps.transform(tps_source)
            tps_attempted = tps
            self.tps_landmarks_frame["fitted_x"] = fitted_landmarks[:, 0]
            self.tps_landmarks_frame["fitted_y"] = fitted_landmarks[:, 1]
            self.tps_landmarks_frame["residual_x"] = (
                fitted_landmarks[:, 0] - tps_target[:, 0]
            )
            self.tps_landmarks_frame["residual_y"] = (
                fitted_landmarks[:, 1] - tps_target[:, 1]
            )
            landmark_residual = np.linalg.norm(fitted_landmarks - tps_target, axis=1)
            tps_meta["deformation_landmark_residual_rmse"] = float(
                np.sqrt(np.mean(np.square(landmark_residual)))
            )
            tps_meta["deformation_landmark_weighted_residual_rmse"] = float(
                np.sqrt(np.average(np.square(landmark_residual), weights=tps_weights))
            )
            coords_ko_tps_attempted = tps.transform(coords_ko_rigid_all)
            coords_ko_aligned = coords_ko_tps_attempted.copy()
            if not self.boundary_pseudo_landmarks_frame.empty:
                pseudo_source = self.boundary_pseudo_landmarks_frame[
                    ["source_x", "source_y"]
                ].to_numpy(dtype=np.float64)
                pseudo_warped = tps.transform(pseudo_source)
                self.boundary_pseudo_landmarks_frame["postwarp_source_x"] = (
                    pseudo_warped[:, 0]
                )
                self.boundary_pseudo_landmarks_frame["postwarp_source_y"] = (
                    pseudo_warped[:, 1]
                )
                postwarp_cosine = _tps_transformed_normal_cosines(
                    tps, self.boundary_pseudo_landmarks_frame
                )
                self.boundary_pseudo_landmarks_frame["postwarp_normal_cosine"] = (
                    postwarp_cosine
                )
                finite_cosine = postwarp_cosine[np.isfinite(postwarp_cosine)]
                tps_meta["boundary_postwarp_normal_cosine_nonnegative_fraction"] = (
                    float(np.mean(finite_cosine >= 0)) if len(finite_cosine) else None
                )
                tps_meta["boundary_postwarp_normal_cosine_median"] = (
                    float(np.median(finite_cosine)) if len(finite_cosine) else None
                )
            guard_enabled = (
                self.tps_guard_knn_jaccard_min is not None
                or self.tps_guard_local_logdist_p95_max is not None
            )
            guard = (
                _deformation_guard_metrics(
                    self.prep["coords_ko_scaled"], coords_ko_aligned, k=self.k_graph
                )
                if guard_enabled
                else {"knn_jaccard": None, "local_log_distance_distortion_p95": None}
            )
            tps_meta["tps_guard_knn_jaccard"] = guard["knn_jaccard"]
            tps_meta["tps_guard_local_logdist_p95"] = guard[
                "local_log_distance_distortion_p95"
            ]
            guard_failed = guard_enabled and (
                self.tps_guard_knn_jaccard_min is not None
                and guard["knn_jaccard"] < self.tps_guard_knn_jaccard_min
                or (
                    self.tps_guard_local_logdist_p95_max is not None
                    and guard["local_log_distance_distortion_p95"]
                    > self.tps_guard_local_logdist_p95_max
                )
            )
            if guard_failed:
                preserve_guard_input = False
                coords_ko_aligned = (
                    self.prep["coords_ko_scaled"].copy()
                    if preserve_guard_input
                    else coords_ko_rigid_all.copy()
                )
                tps = None
                tps_meta["n_tps_fit_spots_attempted"] = int(
                    tps_meta.get("n_tps_fit_spots", len(tps_landmarks))
                )
                tps_meta["n_tps_fit_spots"] = 0
                tps_meta["tps_fit_fraction"] = 0.0
                tps_meta["tps_fallback"] = (
                    "spatial_input_deformation_guard"
                    if preserve_guard_input
                    else "oriented_rigid_deformation_guard"
                )
        else:
            tps = None
            tps_meta["tps_fit_runtime_sec"] = 0.0
            tps_meta["tps_guard_knn_jaccard"] = 1.0
            tps_meta["tps_guard_local_logdist_p95"] = 0.0
            coords_ko_aligned = (
                self.prep["coords_ko_scaled"].copy()
                if preserve_tile_coverage_input or preserve_boundary_guard_input
                else coords_ko_rigid_all.copy()
            )
        tps_meta.update(orientation_meta)
        tps_meta["rigid_anchor_keep_percentile_requested"] = (
            self.rigid_anchor_keep_percentile_requested
        )
        tps_meta["rigid_anchor_keep_percentile_resolved"] = float(
            self.anchor_keep_percentile
        )
        tps_meta["tps_anchor_keep_percentile"] = float(self.anchor_keep_percentile)
        tps_meta["rigid_anchor_count_pre_displacement_trim"] = int(
            self.last_anchor_attempt_diagnostics[
                "latent_anchor_count_pre_spatial_displacement_trim"
            ]
        )
        tps_meta["rigid_anchor_count_post_displacement_trim"] = int(
            self.last_anchor_attempt_diagnostics["post_filter_anchor_count"]
        )
        tps_meta["rigid_anchor_weight_mode"] = "uniform"
        tps_meta["rigid_anchor_positive_weight_count"] = int(
            rigid_positive_weight_count
        )
        tps_meta["rigid_anchor_weight_ess"] = float(rigid_weight_ess)
        tps_meta["rigid_weighted_covariance_rank"] = int(rigid_weighted_covariance_rank)
        tps_meta["min_tps_calibration_anchors"] = int(self.min_tps_calibration_anchors)
        tps_meta["min_tps_calibration_tile_coverage"] = float(
            self.min_tps_calibration_tile_coverage
        )
        tps_meta["preserve_spatial_input_on_insufficient_anchors"] = bool(False)
        tps_meta["preserve_spatial_input_on_deformation_guard"] = bool(False)
        coords_ctrl_ref = self.prep["coords_ctrl_scaled"].copy()
        legacy_ko_to_ctrl = self._build_legacy_ko_to_ctrl_mapping(
            coords_ko_aligned=coords_ko_aligned,
            coords_ctrl_ref=coords_ctrl_ref,
            k_candidates=self.soft_k_candidates,
        )
        ctrl_to_ko = build_soft_mapping_with_dustbin(
            query_coords=coords_ctrl_ref,
            ref_coords=coords_ko_aligned,
            query_latent=self.results["z_ctrl_shared"],
            ref_latent=self.results["z_ko_shared"],
            k_candidates=20,
            alpha=self.soft_alpha,
            temperature=self.soft_temperature,
            outlier_lambda=self.soft_outlier_lambda,
            unmapped_thresh=self.unmapped_thresh,
        )
        ctrl_to_ko["unmapped_method"] = "legacy_dustbin_reverse"
        ctrl_to_ko["unmapped_score_kind"] = "legacy_dustbin_probability"
        ctrl_to_ko["unmapped_call_kind"] = "legacy_threshold"
        spot_support_calibrator = None
        ko_to_ctrl = legacy_ko_to_ctrl
        assign = np.asarray(self.superpoints["ko"]["assign"], dtype=int)
        calibration_spot_mask = np.isin(assign, chosen_support)
        if int(calibration_spot_mask.sum()) < 50:
            calibration_spot_mask = np.asarray(
                legacy_ko_to_ctrl["mapped_mask"], dtype=bool
            )
        if int(calibration_spot_mask.sum()) < 50:
            calibration_spot_mask = np.ones(len(coords_ko_aligned), dtype=bool)
        ko_to_ctrl = self._build_ko_to_ctrl_mapping_for_current_unmapped_method(
            coords_ko_aligned=coords_ko_aligned,
            coords_ctrl_ref=coords_ctrl_ref,
            k_candidates=self.soft_k_candidates,
            calibration_mask=calibration_spot_mask,
            legacy_mapping=legacy_ko_to_ctrl,
        )
        spot_support_calibrator = {
            "calibration_scores": np.asarray(
                ko_to_ctrl["support_score"], dtype=np.float32
            )[calibration_spot_mask].copy(),
            "scale_spatial": float(ko_to_ctrl["scale_spatial"]),
            "scale_latent": float(ko_to_ctrl["scale_latent"]),
            "calibration_n": int(ko_to_ctrl["calibration_n"]),
            "alpha": float(self.support_alpha),
            "tau": float(self.support_tau),
            "scale_quantile": float(self.support_scale_quantile),
            "fdr_alpha": float(self.unmapped_fdr_alpha),
            "unmapped_score_kind": "compat_1_minus_support_pvalue",
            "unmapped_call_kind": "support_qvalue_fdr",
        }
        tps_meta.update(
            {
                "spot_support_scale_spatial": float(ko_to_ctrl["scale_spatial"]),
                "spot_support_scale_latent": float(ko_to_ctrl["scale_latent"]),
                "spot_support_calibration_n": int(ko_to_ctrl["calibration_n"]),
                "pool_support_scale_spatial": (
                    float(pool_support["scale_spatial"])
                    if pool_support is not None
                    else None
                ),
                "pool_support_scale_latent": (
                    float(pool_support["scale_latent"])
                    if pool_support is not None
                    else None
                ),
                "pool_support_calibration_n": (
                    int(pool_support["calibration_n"])
                    if pool_support is not None
                    else None
                ),
            }
        )
        self.mapping = {
            "R0": R0,
            "t0": t0,
            "R0_uniform_shadow": R0_uniform,
            "t0_uniform_shadow": t0_uniform,
            "tps": tps,
            "deformation": tps,
            "coords_ctrl_ref": coords_ctrl_ref,
            "coords_ko_input": self.prep["coords_ko_scaled"].copy(),
            "coords_ko_rigid": coords_ko_rigid_all.copy(),
            "coords_ko_tps_attempted": (
                None
                if coords_ko_tps_attempted is None
                else coords_ko_tps_attempted.copy()
            ),
            "coords_ko_aligned": coords_ko_aligned,
            "tps_attempted": tps_attempted,
            "ko_superpoint_coords_input": np.asarray(
                self.superpoints["ko"]["coords"], dtype=np.float64
            ).copy(),
            "ko_superpoint_coords_rigid": np.asarray(
                ko_pool_rigid, dtype=np.float64
            ).copy(),
            "ko_superpoint_assign": np.asarray(
                self.superpoints["ko"]["assign"], dtype=np.int64
            ).copy(),
            "ctrl_superpoint_coords": np.asarray(
                self.superpoints["ctrl"]["coords"], dtype=np.float64
            ).copy(),
            "tps_target_coords_by_ko_superpoint": np.asarray(
                tps_targets, dtype=np.float64
            ).copy(),
            "ko_to_ctrl": ko_to_ctrl,
            "ctrl_to_ko": ctrl_to_ko,
            "legacy_ko_to_ctrl": legacy_ko_to_ctrl,
            "legacy_ko_to_ctrl_pool": legacy_ko_to_ctrl_pool,
            "pool_support": pool_support,
            "spot_support_calibrator": spot_support_calibrator,
            "tps_support_indices_pre_landmark_cap": chosen_support.copy(),
            "tps_landmark_indices": tps_landmarks.copy(),
            "tps_metadata": tps_meta,
            "alignment_method": "conformal_tps_gate",
        }
        self.mapping["tps_metadata"]["alignment_runtime_sec"] = float(
            time.perf_counter() - align_started
        )
        return self

    def estimate_alignment_uncertainty_pair_posterior(
        self,
        B=200,
        anchor_frac=0.8,
        replace=True,
        seed=0,
        store_samples=False,
        store_pair_samples=False,
        ellipse_level=0.9,
        record_representative_spots=False,
        representative_n_each=5,
        representative_score="ellipse_area",
        pair_candidate_k=None,
        bayesian_alpha=1.0,
        pair_support_alpha=None,
        pair_support_tau=None,
        pair_sampling_tau=None,
        pair_support_scale_quantile=None,
        pair_source_gate_fdr_alpha=None,
        pair_anchor_keep_percentile=None,
        force_pair_candidate_rebuild=False,
        rigid_only=False,
    ):
        if (
            self.prep is None
            or self.anchors is None
            or "coords_ko_aligned" not in self.mapping
        ):
            raise RuntimeError(
                "Run fit() and align() before estimate_alignment_uncertainty_pair_posterior()."
            )
        if len(self.anchors) < 5:
            raise RuntimeError(
                "Need at least 5 anchors to estimate pair-posterior alignment uncertainty."
            )
        rng = np.random.default_rng(seed)
        coords_ctrl = self.prep["coords_ctrl_scaled"]
        coords_ko = self.prep["coords_ko_scaled"]
        anchors_df = self.anchors.reset_index(drop=True)
        n_anchor = len(anchors_df)
        pair_candidate_k = int(pair_candidate_k or self.soft_k_candidates)
        bayesian_alpha = float(bayesian_alpha if bayesian_alpha is not None else 1.0)
        pair_support_alpha = float(
            self.support_alpha if pair_support_alpha is None else pair_support_alpha
        )
        pair_support_tau = float(
            self.support_tau if pair_support_tau is None else pair_support_tau
        )
        pair_sampling_tau = float(
            pair_support_tau if pair_sampling_tau is None else pair_sampling_tau
        )
        pair_support_scale_quantile = float(
            self.support_scale_quantile
            if pair_support_scale_quantile is None
            else pair_support_scale_quantile
        )
        if pair_source_gate_fdr_alpha is None:
            pair_source_gate_fdr_alpha = float(self.tps_fdr_alpha)
        else:
            pair_source_gate_fdr_alpha = float(pair_source_gate_fdr_alpha)
        no_source_gate = pair_source_gate_fdr_alpha < 0.0
        trim_percentile = (
            self.anchor_keep_percentile
            if pair_anchor_keep_percentile is None
            else pair_anchor_keep_percentile
        )
        trim_percentile = None if trim_percentile is None else float(trim_percentile)
        R0 = self.mapping["R0"]
        t0 = self.mapping["t0"]
        ko_pool_rigid0 = apply_rigid_transform(self.superpoints["ko"]["coords"], R0, t0)
        candidate_weight_source = "build_soft_mapping_with_dustbin.map_w"
        source_reliability_kind = "legacy_1_minus_dustbin_probability"
        tau_mode = "legacy_shared"
        source_reliability_tau_source = "legacy_dustbin"
        dustbin_probability_mean = None
        pair_support_pvalue_mean = None
        pair_support_qvalue_mean = None
        pair_candidates = self.mapping.get("pool_support")
        expected_k = min(int(pair_candidate_k), len(self.superpoints["ctrl"]["coords"]))
        if (
            bool(force_pair_candidate_rebuild)
            or pair_candidates is None
            or np.asarray(pair_candidates["cand_idx"]).shape[1] != expected_k
            or (pair_support_alpha != float(self.support_alpha))
            or (pair_support_tau != float(self.support_tau))
            or (pair_support_scale_quantile != float(self.support_scale_quantile))
            or (pair_source_gate_fdr_alpha != float(self.tps_fdr_alpha))
        ):
            anchor_mask = np.zeros(len(ko_pool_rigid0), dtype=bool)
            anchor_mask[anchors_df["ko_index"].to_numpy(dtype=int)] = True
            pair_candidates = build_support_mapping_absolute(
                query_coords=ko_pool_rigid0,
                ref_coords=self.superpoints["ctrl"]["coords"],
                query_latent=self.superpoints["ko"]["z_shared"],
                ref_latent=self.superpoints["ctrl"]["z_shared"],
                k_candidates=pair_candidate_k,
                alpha=pair_support_alpha,
                tau=pair_support_tau,
                scale_quantile=pair_support_scale_quantile,
                calibration_mask=anchor_mask,
                fdr_alpha=max(pair_source_gate_fdr_alpha, 0.0),
            )
        candidate_weight_source = "build_support_mapping_absolute.map_w"
        source_reliability_kind = "support_pvalue"
        tau_mode = (
            "shared"
            if np.isclose(pair_sampling_tau, pair_support_tau)
            else "split_uq_reweight"
        )
        source_reliability_tau_source = "tau_align_support_pvalue"
        if not np.isclose(pair_sampling_tau, pair_support_tau):
            pair_candidates = _reweight_support_candidates_for_sampling(
                pair_candidates, tau=pair_sampling_tau
            )
            candidate_weight_source = (
                "build_support_mapping_absolute.map_w.reweighted_tau_uq"
            )
        map_w = np.asarray(pair_candidates["map_w"], dtype=np.float64)
        mapped_mask = np.asarray(pair_candidates["mapped_mask"], dtype=bool)
        source_reliability_raw = np.asarray(
            pair_candidates["support_pvalue"], dtype=np.float64
        )
        pair_support_pvalue_mean = float(
            np.mean(source_reliability_raw[np.isfinite(source_reliability_raw)])
        )
        pair_support_qvalue_mean = float(
            np.mean(np.asarray(pair_candidates["support_qvalue"], dtype=np.float64))
        )
        source_gate_mask = (
            np.ones(len(mapped_mask), dtype=bool) if no_source_gate else mapped_mask
        )
        valid_mask = (
            source_gate_mask
            & np.isfinite(source_reliability_raw)
            & (map_w.sum(axis=1) > 0.0)
        )
        valid_idx = np.where(valid_mask)[0]
        if len(valid_idx) < 5:
            raise RuntimeError(
                "Too few pair-posterior candidate super-points for alignment uncertainty."
            )
        source_reliability = np.clip(source_reliability_raw[valid_idx], 0.0, None)
        if not np.isfinite(source_reliability).all() or source_reliability.sum() <= 0:
            source_probs = np.full(
                len(valid_idx), 1.0 / len(valid_idx), dtype=np.float64
            )
        else:
            source_probs = source_reliability / source_reliability.sum()
        effective_anchor_count = float(
            1.0 / np.clip(np.sum(source_probs**2), 1e-12, None)
        )
        sample_size = max(5, int(np.ceil(float(anchor_frac) * effective_anchor_count)))
        coords_samples = []
        p_unmapped_samples = []
        mapped_samples = []
        entropy_samples = []
        local_consistency_samples = []
        optional_mapping_samples = {
            "support_score": [],
            "support_pvalue": [],
            "unmapped_qvalue": [],
            "unmapped_called_fdr10": [],
        }
        anchor_fallback_count = 0
        bootstrap_diagnostics = []
        pair_draw_samples = []

        def _final_mapping_from_pair_coords(pair_src_coords, pair_tgt_coords):
            Rb, tb = fit_rigid_transform(pair_src_coords, pair_tgt_coords)
            pair_src_rigid = apply_rigid_transform(pair_src_coords, Rb, tb)
            vec = pair_tgt_coords - pair_src_rigid
            median_vec = np.median(vec, axis=0)
            dev = np.linalg.norm(vec - median_vec, axis=1)
            if trim_percentile is None or trim_percentile >= 100.0:
                thr = np.inf
                chosen = np.arange(len(pair_src_coords))
            else:
                thr = np.percentile(dev, trim_percentile)
                chosen = np.where(dev <= thr)[0]
            if len(chosen) < 5:
                chosen = np.arange(len(pair_src_coords))
            if len(chosen) < 5:
                raise RuntimeError("Too few sampled pair-posterior controls for TPS.")
            if rigid_only:
                R_trim, t_trim = fit_rigid_transform(
                    pair_src_coords[chosen], pair_tgt_coords[chosen]
                )
                coords_ko_aligned_b = apply_rigid_transform(coords_ko, R_trim, t_trim)
                refit_vec = pair_tgt_coords[chosen] - apply_rigid_transform(
                    pair_src_coords[chosen], R_trim, t_trim
                )
            else:
                tps_b = self._fit_thin_plate_spline(
                    pair_src_rigid[chosen], pair_tgt_coords[chosen]
                )
                coords_ko_rigid_all = apply_rigid_transform(coords_ko, Rb, tb)
                coords_ko_aligned_b = tps_b.transform(coords_ko_rigid_all)
            ko_to_ctrl_b = self._build_ko_to_ctrl_mapping_for_current_unmapped_method(
                coords_ko_aligned=coords_ko_aligned_b,
                coords_ctrl_ref=coords_ctrl,
                k_candidates=self.soft_k_candidates,
            )
            diag = {
                "trim_percentile": (
                    np.nan if trim_percentile is None else float(trim_percentile)
                ),
                "trim_threshold": float(thr) if np.isfinite(thr) else np.nan,
                "pairs_before_trim": int(len(pair_src_coords)),
                "pairs_after_trim": int(len(chosen)),
                "trim_fraction": float(
                    1.0 - len(chosen) / max(len(pair_src_coords), 1)
                ),
                "rigid_pair_rmse_before_trim": float(
                    np.sqrt(np.mean(np.sum(vec**2, axis=1)))
                ),
                "rigid_pair_rmse_after_trim": float(
                    np.sqrt(np.mean(np.sum(vec[chosen] ** 2, axis=1)))
                ),
            }
            if rigid_only:
                diag["rigid_refit_pair_rmse"] = float(
                    np.sqrt(np.mean(np.sum(refit_vec**2, axis=1)))
                )
            return (coords_ko_aligned_b, ko_to_ctrl_b, diag)

        def _rigid_only_from_hard_anchors(boot_idx, ctrl_idx, ko_idx, Rb, tb):
            src = self.superpoints["ko"]["coords"][ko_idx]
            tgt = self.superpoints["ctrl"]["coords"][ctrl_idx]
            weights = None
            vec = tgt - apply_rigid_transform(src, Rb, tb)
            dev = np.linalg.norm(vec - np.median(vec, axis=0), axis=1)
            if trim_percentile is None or trim_percentile >= 100.0:
                thr = np.inf
                chosen = np.arange(len(src))
            else:
                thr = np.percentile(dev, trim_percentile)
                chosen = np.where(dev <= thr)[0]
            if len(chosen) < 5:
                chosen = np.arange(len(src))
            R_trim, t_trim = fit_rigid_transform(
                src[chosen],
                tgt[chosen],
                weights=None if weights is None else weights[chosen],
            )
            coords_ko_aligned_b = apply_rigid_transform(coords_ko, R_trim, t_trim)
            ko_to_ctrl_b = self._build_ko_to_ctrl_mapping_for_current_unmapped_method(
                coords_ko_aligned=coords_ko_aligned_b,
                coords_ctrl_ref=coords_ctrl,
                k_candidates=self.soft_k_candidates,
            )
            refit_vec = tgt[chosen] - apply_rigid_transform(src[chosen], R_trim, t_trim)
            diag = {
                "trim_percentile": (
                    np.nan if trim_percentile is None else float(trim_percentile)
                ),
                "trim_threshold": float(thr) if np.isfinite(thr) else np.nan,
                "pairs_before_trim": int(len(src)),
                "pairs_after_trim": int(len(chosen)),
                "trim_fraction": float(1.0 - len(chosen) / max(len(src), 1)),
                "rigid_pair_rmse_before_trim": float(
                    np.sqrt(np.mean(np.sum(vec**2, axis=1)))
                ),
                "rigid_pair_rmse_after_trim": float(
                    np.sqrt(np.mean(np.sum(vec[chosen] ** 2, axis=1)))
                ),
                "rigid_refit_pair_rmse": float(
                    np.sqrt(np.mean(np.sum(refit_vec**2, axis=1)))
                ),
            }
            return (coords_ko_aligned_b, ko_to_ctrl_b, diag)

        def _final_mapping_from_hard_anchor_bootstrap():
            sample_n = max(5, int(np.ceil(float(anchor_frac) * n_anchor)))
            boot_idx = rng.choice(n_anchor, size=sample_n, replace=replace)
            ctrl_idx = anchors_df.loc[boot_idx, "ctrl_index"].to_numpy(dtype=int)
            ko_idx = anchors_df.loc[boot_idx, "ko_index"].to_numpy(dtype=int)
            Rb, tb = fit_rigid_transform(
                self.superpoints["ko"]["coords"][ko_idx],
                self.superpoints["ctrl"]["coords"][ctrl_idx],
                weights=None,
            )
            if rigid_only:
                return _rigid_only_from_hard_anchors(boot_idx, ctrl_idx, ko_idx, Rb, tb)
            ko_pool_rigid = apply_rigid_transform(
                self.superpoints["ko"]["coords"], Rb, tb
            )
            fallback_anchor_mask = np.zeros(len(ko_pool_rigid), dtype=bool)
            fallback_anchor_mask[ko_idx] = True
            ko_to_ctrl_pool = build_support_mapping_absolute(
                query_coords=ko_pool_rigid,
                ref_coords=self.superpoints["ctrl"]["coords"],
                query_latent=self.superpoints["ko"]["z_shared"],
                ref_latent=self.superpoints["ctrl"]["z_shared"],
                k_candidates=self.soft_k_candidates,
                alpha=pair_support_alpha,
                tau=pair_support_tau,
                scale_quantile=pair_support_scale_quantile,
                calibration_mask=fallback_anchor_mask,
                fdr_alpha=max(pair_source_gate_fdr_alpha, 0.0),
            )
            if no_source_gate:
                mapped_idx = np.arange(len(ko_to_ctrl_pool["target_coords"]), dtype=int)
            else:
                mapped_idx = np.where(ko_to_ctrl_pool["mapped_mask"])[0]
            if len(mapped_idx) < 5:
                raise RuntimeError(
                    "Too few pooled mapped super-points for fallback TPS."
                )
            vec = (
                ko_to_ctrl_pool["target_coords"][mapped_idx] - ko_pool_rigid[mapped_idx]
            )
            median_vec = np.median(vec, axis=0)
            dev = np.linalg.norm(vec - median_vec, axis=1)
            if trim_percentile is None or trim_percentile >= 100.0:
                thr = np.inf
                chosen = mapped_idx
            else:
                thr = np.percentile(dev, trim_percentile)
                chosen = mapped_idx[dev <= thr]
            if len(chosen) < 5:
                chosen = mapped_idx
            tps_b = self._fit_thin_plate_spline(
                ko_pool_rigid[chosen], ko_to_ctrl_pool["target_coords"][chosen]
            )
            coords_ko_rigid_all = apply_rigid_transform(coords_ko, Rb, tb)
            coords_ko_aligned_b = tps_b.transform(coords_ko_rigid_all)
            ko_to_ctrl_b = self._build_ko_to_ctrl_mapping_for_current_unmapped_method(
                coords_ko_aligned=coords_ko_aligned_b,
                coords_ctrl_ref=coords_ctrl,
                k_candidates=self.soft_k_candidates,
            )
            diag = {
                "trim_percentile": (
                    np.nan if trim_percentile is None else float(trim_percentile)
                ),
                "trim_threshold": float(thr) if np.isfinite(thr) else np.nan,
                "pairs_before_trim": int(len(mapped_idx)),
                "pairs_after_trim": int(len(chosen)),
                "trim_fraction": float(1.0 - len(chosen) / max(len(mapped_idx), 1)),
                "rigid_pair_rmse_before_trim": float(
                    np.sqrt(np.mean(np.sum(vec**2, axis=1)))
                ),
                "rigid_pair_rmse_after_trim": float(
                    np.sqrt(
                        np.mean(
                            np.sum(
                                (
                                    ko_to_ctrl_pool["target_coords"][chosen]
                                    - ko_pool_rigid[chosen]
                                )
                                ** 2,
                                axis=1,
                            )
                        )
                    )
                ),
            }
            return (coords_ko_aligned_b, ko_to_ctrl_b, diag)

        for bootstrap_id in range(int(B)):
            sampled_pair_record = {
                "bootstrap_id": int(bootstrap_id + 1),
                "status": "failed",
                "source_indices": np.asarray([], dtype=np.int32),
                "target_indices": np.asarray([], dtype=np.int32),
            }
            replicate_diag = {
                "bootstrap_id": int(bootstrap_id + 1),
                "draw_size": int(sample_size),
                "source_pool_size": int(len(valid_idx)),
                "fallback_used": False,
                "status": "failed",
            }
            try:
                if bayesian_alpha > 0:
                    gamma_shape = np.clip(
                        bayesian_alpha * effective_anchor_count * source_probs,
                        1e-06,
                        None,
                    )
                    source_probs_b = rng.gamma(shape=gamma_shape, scale=1.0)
                    if (
                        not np.isfinite(source_probs_b).all()
                        or source_probs_b.sum() <= 0
                    ):
                        source_probs_b = source_probs
                    else:
                        source_probs_b = source_probs_b / source_probs_b.sum()
                else:
                    source_probs_b = source_probs
                draw_size = sample_size
                draw_replace = bool(replace)
                if not draw_replace:
                    draw_size = min(draw_size, len(valid_idx))
                source_pos = rng.choice(
                    len(valid_idx),
                    size=draw_size,
                    replace=draw_replace,
                    p=source_probs_b,
                )
                sampled_source_idx = valid_idx[source_pos]
                replicate_diag["sampled_source_count"] = int(len(sampled_source_idx))
                used_source_idx = []
                sampled_target_idx = []
                for source_i in sampled_source_idx:
                    cand = pair_candidates["cand_idx"][source_i]
                    weights = map_w[source_i, : len(cand)]
                    total = float(weights.sum())
                    if total <= 0 or not np.isfinite(total):
                        continue
                    local_j = int(rng.choice(len(cand), p=weights / total))
                    used_source_idx.append(int(source_i))
                    sampled_target_idx.append(int(cand[local_j]))
                if len(used_source_idx) < 5:
                    raise RuntimeError("Too few sampled pair-posterior pairs.")
                replicate_diag["pairs_before_unique"] = int(len(used_source_idx))
                _, unique_pos = np.unique(
                    np.asarray(used_source_idx, dtype=int), return_index=True
                )
                unique_pos = np.sort(unique_pos)
                used_source_idx = np.asarray(used_source_idx, dtype=int)[unique_pos]
                sampled_target_idx = np.asarray(sampled_target_idx, dtype=int)[
                    unique_pos
                ]
                if len(used_source_idx) < 5:
                    raise RuntimeError(
                        "Too few unique sampled pair-posterior source super-points."
                    )
                replicate_diag["unique_source_count"] = int(len(used_source_idx))
                replicate_diag["unique_target_count"] = int(
                    len(np.unique(sampled_target_idx))
                )
                coords_ko_aligned_b, ko_to_ctrl_b, fit_diag = (
                    _final_mapping_from_pair_coords(
                        self.superpoints["ko"]["coords"][used_source_idx],
                        self.superpoints["ctrl"]["coords"][sampled_target_idx],
                    )
                )
                replicate_diag.update(fit_diag)
                replicate_diag["status"] = "pair_posterior"
                sampled_pair_record = {
                    "bootstrap_id": int(bootstrap_id + 1),
                    "status": "pair_posterior",
                    "source_indices": np.asarray(used_source_idx, dtype=np.int32),
                    "target_indices": np.asarray(sampled_target_idx, dtype=np.int32),
                }
            except Exception:
                anchor_fallback_count += 1
                replicate_diag["fallback_used"] = True
                try:
                    coords_ko_aligned_b, ko_to_ctrl_b, fit_diag = (
                        _final_mapping_from_hard_anchor_bootstrap()
                    )
                    replicate_diag.update(fit_diag)
                    replicate_diag["status"] = "hard_anchor_fallback"
                    sampled_pair_record["status"] = "hard_anchor_fallback"
                except Exception as fallback_exc:
                    replicate_diag["error_type"] = type(fallback_exc).__name__
                    replicate_diag["error_message"] = str(fallback_exc)
                    bootstrap_diagnostics.append(replicate_diag)
                    continue
            coords_samples.append(coords_ko_aligned_b.astype(np.float32))
            p_unmapped_samples.append(ko_to_ctrl_b["p_unmapped"].astype(np.float32))
            mapped_samples.append(ko_to_ctrl_b["mapped_mask"].astype(np.float32))
            entropy_samples.append(ko_to_ctrl_b["entropy"].astype(np.float32))
            local_consistency_samples.append(
                ko_to_ctrl_b["local_consistency"].astype(np.float32)
            )
            self._append_optional_mapping_samples(
                ko_to_ctrl_b, optional_mapping_samples
            )
            bootstrap_diagnostics.append(replicate_diag)
            pair_draw_samples.append(sampled_pair_record)
        if len(coords_samples) == 0:
            raise RuntimeError(
                "Pair-posterior alignment uncertainty bootstrap failed on all replicates."
            )
        coord_stack = np.stack(coords_samples, axis=0)
        aligned_mean, aligned_cov = _compute_pointwise_covariance(coord_stack)
        aligned_sd = np.sqrt(
            np.clip(np.diagonal(aligned_cov, axis1=1, axis2=2), 0.0, None)
        ).astype(np.float32)
        radial_dev = np.linalg.norm(coord_stack - aligned_mean[None, :, :], axis=2)
        radius_q90 = _safe_quantile(
            radial_dev, ellipse_level, axis=0, default=0.0
        ).astype(np.float32)
        trace_cov = np.trace(aligned_cov, axis1=1, axis2=2).astype(np.float32)
        ellipse_area = np.zeros(len(aligned_mean), dtype=np.float32)
        ellipse_axes = np.zeros((len(aligned_mean), 2), dtype=np.float32)
        ellipse_angle = np.zeros(len(aligned_mean), dtype=np.float32)
        for i in range(len(aligned_mean)):
            a, b, ang = _ellipse_axes_angle_from_cov(
                aligned_cov[i], level=ellipse_level
            )
            ellipse_axes[i] = np.array([a, b], dtype=np.float32)
            ellipse_angle[i] = ang
            ellipse_area[i] = float(np.pi * a * b)
        p_unmapped_stack = np.stack(p_unmapped_samples, axis=0)
        mapped_stack = np.stack(mapped_samples, axis=0)
        entropy_stack = np.stack(entropy_samples, axis=0)
        local_consistency_stack = np.stack(local_consistency_samples, axis=0)
        finite_reliability = source_reliability_raw[np.isfinite(source_reliability_raw)]
        uq = {
            "uq_mode": "internal_pair_posterior_bayesian_anchor",
            "covariance_source": "scalestko_pair_posterior_bayesian_anchor_bootstrap",
            "internal_uq_mode": "pair_posterior_bayesian_anchor",
            "pair_candidate_k": int(pair_candidate_k),
            "bayesian_alpha": float(bayesian_alpha),
            "pair_support_alpha": float(pair_support_alpha),
            "pair_support_tau": float(pair_support_tau),
            "pair_sampling_tau": float(pair_sampling_tau),
            "tau_align": float(pair_support_tau),
            "tau_uq": float(pair_sampling_tau),
            "tau_mode": str(tau_mode),
            "pair_support_scale_quantile": float(pair_support_scale_quantile),
            "pair_source_gate_fdr_alpha": float(pair_source_gate_fdr_alpha),
            "pair_source_gate_kind": "none" if no_source_gate else "qvalue",
            "pair_anchor_keep_percentile": (
                np.nan if trim_percentile is None else float(trim_percentile)
            ),
            "pair_entropy_mean": float(np.mean(pair_candidates["entropy"][valid_idx])),
            "dustbin_probability_mean": dustbin_probability_mean,
            "pair_support_pvalue_mean": pair_support_pvalue_mean,
            "pair_support_qvalue_mean": pair_support_qvalue_mean,
            "valid_source_count": int(len(valid_idx)),
            "candidate_source_count": int(len(mapped_mask)),
            "valid_source_fraction": float(len(valid_idx) / max(len(mapped_mask), 1)),
            "source_gate_mapped_fraction": (
                float(np.mean(mapped_mask)) if len(mapped_mask) else np.nan
            ),
            "source_reliability_mean": (
                float(np.mean(finite_reliability))
                if len(finite_reliability)
                else np.nan
            ),
            "source_reliability_valid_mean": (
                float(np.mean(source_reliability))
                if len(source_reliability)
                else np.nan
            ),
            "pair_candidate_top1_weight_mean": (
                float(np.mean(np.max(map_w[valid_idx], axis=1)))
                if len(valid_idx)
                else np.nan
            ),
            "pair_candidate_effective_n_mean": (
                float(
                    np.mean(
                        1.0
                        / np.clip(
                            np.sum(np.square(map_w[valid_idx]), axis=1), 1e-12, None
                        )
                    )
                )
                if len(valid_idx)
                else np.nan
            ),
            "pair_candidate_entropy_norm_mean": (
                float(
                    np.mean(
                        np.asarray(pair_candidates["entropy"], dtype=np.float64)[
                            valid_idx
                        ]
                        / max(np.log(max(pair_candidate_k, 2)), 1e-12)
                    )
                )
                if len(valid_idx)
                else np.nan
            ),
            "effective_anchor_count": float(effective_anchor_count),
            "anchor_fallback_count": int(anchor_fallback_count),
            "candidate_weight_source": candidate_weight_source,
            "source_reliability_kind": source_reliability_kind,
            "source_reliability_tau_source": source_reliability_tau_source,
            "unmapped_score_kind": str(
                self.mapping["ko_to_ctrl"].get(
                    "unmapped_score_kind", "legacy_dustbin_probability"
                )
            ),
            "unmapped_call_kind": str(
                self.mapping["ko_to_ctrl"].get("unmapped_call_kind", "legacy_threshold")
            ),
            "bootstrap_repeats_requested": int(B),
            "bootstrap_repeats_kept": int(coord_stack.shape[0]),
            "ellipse_level": float(ellipse_level),
            "aligned_mean": aligned_mean.astype(np.float32),
            "aligned_cov": aligned_cov.astype(np.float32),
            "aligned_sd": aligned_sd.astype(np.float32),
            "radius_q": radius_q90.astype(np.float32),
            "ellipse_axes": ellipse_axes.astype(np.float32),
            "ellipse_angle_deg": ellipse_angle.astype(np.float32),
            "ellipse_area": ellipse_area.astype(np.float32),
            "trace_cov": trace_cov.astype(np.float32),
            "p_unmapped_mean": p_unmapped_stack.mean(axis=0).astype(np.float32),
            "p_unmapped_q05": _safe_quantile(
                p_unmapped_stack, 0.05, axis=0, default=0.0
            ).astype(np.float32),
            "p_unmapped_q95": _safe_quantile(
                p_unmapped_stack, 0.95, axis=0, default=0.0
            ).astype(np.float32),
            "mapped_frequency": mapped_stack.mean(axis=0).astype(np.float32),
            "entropy_mean": entropy_stack.mean(axis=0).astype(np.float32),
            "local_consistency_mean": local_consistency_stack.mean(axis=0).astype(
                np.float32
            ),
            "pair_candidate_diagnostics": {
                "cand_idx": np.asarray(pair_candidates["cand_idx"], dtype=np.int32),
                "map_w": map_w.astype(np.float32),
                "entropy": np.asarray(pair_candidates["entropy"], dtype=np.float32),
                "mapped_mask": np.asarray(mapped_mask, dtype=bool),
                "valid_source_mask": np.asarray(valid_mask, dtype=bool),
                "source_reliability": np.asarray(
                    source_reliability_raw, dtype=np.float32
                ),
                "source_probs": source_probs.astype(np.float32),
                "valid_idx": valid_idx.astype(np.int32),
                "support_pvalue": np.asarray(
                    pair_candidates.get(
                        "support_pvalue", np.full(len(mapped_mask), np.nan)
                    ),
                    dtype=np.float32,
                ),
                "support_qvalue": np.asarray(
                    pair_candidates.get(
                        "support_qvalue", np.full(len(mapped_mask), np.nan)
                    ),
                    dtype=np.float32,
                ),
                "cost": np.asarray(
                    pair_candidates.get("cost", np.full_like(map_w, np.nan)),
                    dtype=np.float32,
                ),
                "tau_align": np.full(
                    len(mapped_mask), float(pair_support_tau), dtype=np.float32
                ),
                "tau_uq": np.full(
                    len(mapped_mask), float(pair_sampling_tau), dtype=np.float32
                ),
            },
            "bootstrap_replicate_diagnostics": bootstrap_diagnostics,
        }
        if rigid_only:
            uq["replicate_deformation"] = "rigid_only"
        if store_samples:
            uq["aligned_samples"] = coord_stack.astype(np.float32)
            uq["p_unmapped_samples"] = p_unmapped_stack.astype(np.float32)
        if store_pair_samples:
            uq["pair_draw_samples"] = pair_draw_samples
        self._add_optional_mapping_sample_summaries(
            uq,
            optional_mapping_samples,
            n_replicates=coord_stack.shape[0],
            store_samples=store_samples,
        )
        if representative_score not in uq:
            raise KeyError(
                f"representative_score='{representative_score}' is not available in alignment_uq."
            )
        if record_representative_spots:
            selected = _select_representative_spot_indices(
                uq[representative_score], n_each=representative_n_each
            )
            idx = selected["combined"]
            labels = selected["labels"]
            if idx.size > 0:
                uq["representative_spots"] = {
                    "score_name": str(representative_score),
                    "n_each_requested": int(representative_n_each),
                    "selected_indices": idx.astype(np.int32),
                    "category": labels,
                    "score_value": uq[representative_score][idx].astype(np.float32),
                    "bootstrap_coords": coord_stack[:, idx, :].astype(np.float32),
                    "aligned_mean": aligned_mean[idx].astype(np.float32),
                    "aligned_cov": aligned_cov[idx].astype(np.float32),
                    "aligned_sd": aligned_sd[idx].astype(np.float32),
                    "ellipse_area": ellipse_area[idx].astype(np.float32),
                    "trace_cov": trace_cov[idx].astype(np.float32),
                    "p_unmapped_mean": uq["p_unmapped_mean"][idx].astype(np.float32),
                    "mapped_frequency": uq["mapped_frequency"][idx].astype(np.float32),
                    "entropy_mean": uq["entropy_mean"][idx].astype(np.float32),
                    "local_consistency_mean": uq["local_consistency_mean"][idx].astype(
                        np.float32
                    ),
                    "high_indices": selected["high"].astype(np.int32),
                    "medium_indices": selected["medium"].astype(np.int32),
                    "low_indices": selected["low"].astype(np.int32),
                }
        self.results["alignment_uq"] = uq
        return self
