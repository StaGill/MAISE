"""Rigid and thin-plate-spline transforms used by MAISE-map."""

from __future__ import annotations
import numpy as np


def fit_rigid_transform(src, tgt, weights=None):
    """Fit the same 2D rigid transform used by ScaleSTKO alignment."""
    src = np.asarray(src, dtype=np.float64)
    tgt = np.asarray(tgt, dtype=np.float64)
    if src.shape != tgt.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("Rigid source and target must have matching (n, 2) shapes.")
    if not np.all(np.isfinite(src)) or not np.all(np.isfinite(tgt)):
        raise ValueError("Rigid source and target coordinates must be finite.")
    if weights is None:
        src_mean = src.mean(axis=0)
        tgt_mean = tgt.mean(axis=0)
        normalized_weights = None
    else:
        weights = np.asarray(weights, dtype=np.float64)
        if (
            weights.shape != (len(src),)
            or not np.all(np.isfinite(weights))
            or np.any(weights < 0)
            or (float(weights.sum()) <= 0)
        ):
            raise ValueError(
                "Rigid weights must be finite, nonnegative, and have positive sum."
            )
        normalized_weights = weights / float(weights.sum())
        src_mean = np.sum(src * normalized_weights[:, None], axis=0)
        tgt_mean = np.sum(tgt * normalized_weights[:, None], axis=0)
    x = src - src_mean
    y = tgt - tgt_mean
    h = (
        x.T @ y
        if normalized_weights is None
        else x.T @ (normalized_weights[:, None] * y)
    )
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    t = tgt_mean - src_mean @ r.T
    return (r.astype(np.float32), t.astype(np.float32))


def apply_rigid_transform(coords, r, t):
    """Apply a 2D rigid transform in ScaleSTKO's row-vector convention."""
    return np.asarray(coords) @ np.asarray(r).T + np.asarray(t)


class ThinPlateSpline2D:
    """2D TPS with kernel r^2 log(r^2), affine block [1, x, y], and ridge on K."""

    kernel_name = "r2_log_r2_clipped_1e-12"

    def __init__(
        self,
        src,
        w,
        a,
        *,
        ridge_argument=None,
        rho_argument=None,
        effective_lambda=None,
        solve_residual_max_abs=None,
        solve_residual_float64_max_abs=None,
    ):
        self.src = np.asarray(src, dtype=np.float32)
        self.W = np.asarray(w, dtype=np.float32)
        self.A = np.asarray(a, dtype=np.float32)
        self.ridge_argument = ridge_argument
        self.rho_argument = rho_argument
        self.effective_lambda = effective_lambda
        self.solve_residual_max_abs = (
            None if solve_residual_max_abs is None else float(solve_residual_max_abs)
        )
        self.solve_residual_float64_max_abs = (
            None
            if solve_residual_float64_max_abs is None
            else float(solve_residual_float64_max_abs)
        )
        self.n_tps_landmarks = int(len(self.src))
        self.penalty_mode = "n_tps_rho" if rho_argument is not None else "raw_tps_ridge"

    @staticmethod
    def _kernel(d2):
        r2 = np.clip(d2, 1e-12, None)
        return r2 * np.log(r2)

    @staticmethod
    def resolve_penalty(n_tps_landmarks, *, ridge=0.001, rho=None):
        """Resolve the raw K-block coefficient without changing legacy ridge semantics."""
        n_tps_landmarks = int(n_tps_landmarks)
        if (ridge is None) == (rho is None):
            raise ValueError(
                "Exactly one of TPS `ridge` (raw lambda) and `rho` (lambda=n_tps*rho) must be provided."
            )

        def scalar(name, value):
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(f"TPS {name} cannot be boolean.")
            array = np.asarray(value)
            if array.ndim != 0:
                raise ValueError(f"TPS {name} must be a scalar.")
            return float(array)

        if ridge is not None:
            ridge = scalar("ridge", ridge)
            if not np.isfinite(ridge) or ridge < 0:
                raise ValueError("TPS ridge must be finite and nonnegative.")
            return {
                "penalty_mode": "raw_tps_ridge",
                "ridge_argument": ridge,
                "rho_argument": None,
                "n_tps_landmarks": n_tps_landmarks,
                "effective_lambda": ridge,
                "lambda_formula": "raw_tps_ridge",
            }
        rho = scalar("rho", rho)
        if not np.isfinite(rho) or rho < 0:
            raise ValueError("TPS rho must be finite and nonnegative.")
        if n_tps_landmarks < 3:
            raise ValueError("TPS rho mode requires at least three final landmarks.")
        effective_lambda = float(n_tps_landmarks * rho)
        if not np.isfinite(effective_lambda):
            raise ValueError("Resolved TPS lambda must be finite.")
        return {
            "penalty_mode": "n_tps_rho",
            "ridge_argument": None,
            "rho_argument": rho,
            "n_tps_landmarks": n_tps_landmarks,
            "effective_lambda": effective_lambda,
            "lambda_formula": "n_tps_post_cap_times_rho",
        }

    @classmethod
    def fit(cls, src, tgt, ridge=0.001, weights=None, *, rho=None):
        src = np.asarray(src, dtype=np.float64)
        tgt = np.asarray(tgt, dtype=np.float64)
        if src.ndim != 2 or src.shape[1] != 2:
            raise ValueError("TPS source coordinates must have shape (n, 2).")
        if tgt.shape != src.shape:
            raise ValueError(
                "TPS target coordinates must have the same shape as source."
            )
        if not np.all(np.isfinite(src)) or not np.all(np.isfinite(tgt)):
            raise ValueError("TPS source and target coordinates must be finite.")
        n = len(src)
        penalty = cls.resolve_penalty(n, ridge=ridge, rho=rho)
        if weights is None:
            normalized_weights = None
        else:
            normalized_weights = np.asarray(weights, dtype=np.float64).reshape(-1)
            if len(normalized_weights) != n:
                raise ValueError("TPS weights must have one value per source point.")
            if not np.all(np.isfinite(normalized_weights)) or np.any(
                normalized_weights <= 0
            ):
                raise ValueError("TPS weights must be finite and strictly positive.")
            normalized_weights = normalized_weights / normalized_weights.mean()
        if n < 3:
            a = np.zeros((3, 2), dtype=np.float64)
            a[1:, :] = np.eye(2)
            return cls(
                src,
                np.zeros((n, 2), dtype=np.float64),
                a,
                ridge_argument=penalty["ridge_argument"],
                rho_argument=penalty["rho_argument"],
                effective_lambda=penalty["effective_lambda"],
                solve_residual_max_abs=0.0,
                solve_residual_float64_max_abs=0.0,
            )
        diff = src[:, None, :] - src[None, :, :]
        d2 = np.sum(diff**2, axis=2)
        k = cls._kernel(d2)
        p = np.column_stack([np.ones(n), src])
        o = np.zeros((3, 3))
        ridge_diagonal = (
            np.ones(n, dtype=np.float64)
            if normalized_weights is None
            else 1.0 / normalized_weights
        )
        l = np.block(
            [[k + penalty["effective_lambda"] * np.diag(ridge_diagonal), p], [p.T, o]]
        )
        y = np.vstack([tgt, np.zeros((3, 2))])
        params = np.linalg.solve(l, y)
        solve_residual = float(
            np.max(np.abs(l @ params - y)) / max(1.0, float(np.max(np.abs(y))))
        )
        result = cls(
            src,
            params[:n],
            params[n:],
            ridge_argument=penalty["ridge_argument"],
            rho_argument=penalty["rho_argument"],
            effective_lambda=penalty["effective_lambda"],
            solve_residual_float64_max_abs=solve_residual,
        )
        applied_params = np.vstack(
            [result.W.astype(np.float64), result.A.astype(np.float64)]
        )
        result.solve_residual_max_abs = float(
            np.max(np.abs(l @ applied_params - y)) / max(1.0, float(np.max(np.abs(y))))
        )
        return result

    def transform(self, coords):
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError("TPS transform coordinates must have shape (n, 2).")
        if not np.all(np.isfinite(coords)):
            raise ValueError("TPS transform coordinates must be finite.")
        diff = coords[:, None, :] - self.src[None, :, :]
        d2 = np.sum(diff**2, axis=2)
        k = self._kernel(d2)
        p = np.column_stack([np.ones(len(coords)), coords])
        return (k @ self.W + p @ self.A).astype(np.float32)

    def jacobian(self, coords):
        """Evaluate the analytic TPS Jacobian in output-by-input convention."""
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError("TPS Jacobian coordinates must have shape (n, 2).")
        if not np.all(np.isfinite(coords)):
            raise ValueError("TPS Jacobian coordinates must be finite.")
        source = self.src.astype(np.float64)
        weights = self.W.astype(np.float64)
        affine = self.A.astype(np.float64)
        diff = coords[:, None, :] - source[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        active = d2 > 1e-12
        log_term = np.zeros_like(d2)
        log_term[active] = np.log(d2[active]) + 1.0
        grad_x = 2.0 * diff[:, :, 0] * log_term
        grad_y = 2.0 * diff[:, :, 1] * log_term
        derivative_x = grad_x @ weights + affine[1][None, :]
        derivative_y = grad_y @ weights + affine[2][None, :]
        output = np.empty((len(coords), 2, 2), dtype=np.float64)
        output[:, :, 0] = derivative_x
        output[:, :, 1] = derivative_y
        return output

    def jacobian_determinant(self, coords):
        return np.linalg.det(self.jacobian(coords))

    def inverse_transform(
        self, target, *, initial=None, tolerance=5e-07, max_iterations=40
    ):
        """Invert a fold-free TPS with vectorized damped Newton iterations."""
        target = np.asarray(target, dtype=np.float64)
        if target.ndim != 2 or target.shape[1] != 2:
            raise ValueError("TPS inverse targets must have shape (n, 2).")
        if not np.all(np.isfinite(target)):
            raise ValueError("TPS inverse targets must be finite.")
        tolerance = float(tolerance)
        max_iterations = int(max_iterations)
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("TPS inverse tolerance must be finite and positive.")
        if max_iterations < 1:
            raise ValueError("TPS inverse max_iterations must be positive.")
        estimate = (
            target.copy()
            if initial is None
            else np.asarray(initial, dtype=np.float64).copy()
        )
        if estimate.shape != target.shape or not np.all(np.isfinite(estimate)):
            raise ValueError(
                "TPS inverse initial coordinates must match finite targets."
            )
        best_error = np.full(len(target), np.inf, dtype=np.float64)
        for _ in range(max_iterations):
            predicted = self.transform(estimate).astype(np.float64)
            residual = predicted - target
            error = np.linalg.norm(residual, axis=1)
            if float(np.max(error, initial=0.0)) <= tolerance:
                return estimate
            jacobian = self.jacobian(estimate)
            determinant = np.linalg.det(jacobian)
            if np.any(~np.isfinite(determinant)) or np.any(
                np.abs(determinant) <= 1e-10
            ):
                raise ValueError("TPS inverse encountered a singular Jacobian.")
            step = np.linalg.solve(jacobian, residual[..., None])[..., 0]
            candidate = estimate - step
            candidate_error = np.linalg.norm(
                self.transform(candidate).astype(np.float64) - target, axis=1
            )
            worse = candidate_error > error
            if np.any(worse):
                candidate[worse] = estimate[worse] - 0.5 * step[worse]
                candidate_error[worse] = np.linalg.norm(
                    self.transform(candidate[worse]).astype(np.float64) - target[worse],
                    axis=1,
                )
            improved = candidate_error < best_error
            best_error[improved] = candidate_error[improved]
            estimate = candidate
        final_error = np.linalg.norm(
            self.transform(estimate).astype(np.float64) - target, axis=1
        )
        if float(np.max(final_error, initial=0.0)) > tolerance:
            raise ValueError(
                f"TPS inverse did not converge: max_error={float(np.max(final_error)):.6g}, tolerance={tolerance:.6g}."
            )
        return estimate
