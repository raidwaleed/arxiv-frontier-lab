from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import CubicSpline


@dataclass(frozen=True)
class GridSpec:
    """Uniform 1D or 2D spatial grid specification for density trajectory profiling."""

    ndim: int
    bounds: Tuple[Tuple[float, float], ...]
    shape: Tuple[int, ...]
    axes: Tuple[np.ndarray, ...]
    edges: Tuple[np.ndarray, ...]
    points: np.ndarray  # shape (N_pts, ndim)
    cell_volume: float

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])


def make_1d_grid(low: float = -4.0, high: float = 4.0, n: int = 256) -> GridSpec:
    """Create a uniform cell-centered 1D grid on [low, high]."""
    if n < 8:
        raise ValueError("Grid resolution n must be >= 8.")
    if high <= low:
        raise ValueError("Grid upper bound must exceed lower bound.")
    edges = np.linspace(low, high, n + 1, dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    dx = float(centers[1] - centers[0])
    points = centers[:, None]
    return GridSpec(
        ndim=1,
        bounds=((float(low), float(high)),),
        shape=(n,),
        axes=(centers,),
        edges=(edges,),
        points=points,
        cell_volume=dx,
    )


def make_ramachandran_grid(n: int = 64) -> GridSpec:
    """Create a 2D Ramachandran dihedral-angle grid on [-pi, pi]^2 for (phi, psi)."""
    if n < 8:
        raise ValueError("Grid resolution n must be >= 8.")
    low, high = -math.pi, math.pi
    edges_phi = np.linspace(low, high, n + 1, dtype=np.float64)
    edges_psi = np.linspace(low, high, n + 1, dtype=np.float64)
    c_phi = 0.5 * (edges_phi[:-1] + edges_phi[1:])
    c_psi = 0.5 * (edges_psi[:-1] + edges_psi[1:])
    d_phi = float(c_phi[1] - c_phi[0])
    d_psi = float(c_psi[1] - c_psi[0])
    phi_mesh, psi_mesh = np.meshgrid(c_phi, c_psi, indexing="ij")
    points = np.stack([phi_mesh, psi_mesh], axis=-1).reshape(-1, 2)
    return GridSpec(
        ndim=2,
        bounds=((low, high), (low, high)),
        shape=(n, n),
        axes=(c_phi, c_psi),
        edges=(edges_phi, edges_psi),
        points=points,
        cell_volume=d_phi * d_psi,
    )


@dataclass(frozen=True)
class GaussianMixture:
    """Exact 1D or 2D Gaussian Mixture distribution."""

    weights: np.ndarray  # (M,)
    means: np.ndarray    # (M, D)
    covs: np.ndarray     # (M, D, D)
    labels: Tuple[str, ...]

    def __post_init__(self) -> None:
        w = np.asarray(self.weights, dtype=np.float64)
        mu = np.asarray(self.means, dtype=np.float64)
        cov = np.asarray(self.covs, dtype=np.float64)
        if w.ndim != 1 or mu.ndim != 2 or cov.ndim != 3:
            raise ValueError("Invalid GMM parameter dimensions.")
        if not (w.shape[0] == mu.shape[0] == cov.shape[0]):
            raise ValueError("Mismatched component count across weights, means, covs.")
        if np.any(w <= 0.0) or not math.isclose(float(np.sum(w)), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("Weights must be positive and sum to 1.")
        object.__setattr__(self, "weights", w / float(np.sum(w)))
        object.__setattr__(self, "means", mu)
        object.__setattr__(self, "covs", cov)

    @property
    def dim(self) -> int:
        return int(self.means.shape[1])

    @property
    def n_components(self) -> int:
        return int(self.weights.shape[0])

    def density(self, points: np.ndarray) -> np.ndarray:
        """Evaluate exact unnormalized-on-grid continuous GMM density at points (N, D)."""
        pts = np.asarray(points, dtype=np.float64)
        if pts.ndim == 1:
            pts = pts[:, None]
        d = self.dim
        out = np.zeros(pts.shape[0], dtype=np.float64)
        two_pi_d = (2.0 * math.pi) ** d
        for k in range(self.n_components):
            diff = pts - self.means[k][None, :]
            inv_c = np.linalg.inv(self.covs[k])
            det_c = float(np.linalg.det(self.covs[k]))
            inv_diff = np.einsum("ni,ij->nj", diff, inv_c)
            quad = np.sum(diff * inv_diff, axis=1)
            norm = 1.0 / math.sqrt(two_pi_d * det_c)
            out += self.weights[k] * norm * np.exp(-0.5 * quad)
        return out

    def grid_density(self, grid: GridSpec) -> np.ndarray:
        """Evaluate grid-normalized probability density on `grid` (sum(p) * cell_volume == 1)."""
        raw = self.density(grid.points)
        z = float(np.sum(raw) * grid.cell_volume)
        return (raw / z).reshape(grid.shape)

    def sample(self, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Draw exact i.i.d. samples of shape (n_samples, dim)."""
        comp_idx = rng.choice(self.n_components, size=n_samples, p=self.weights)
        out = np.zeros((n_samples, self.dim), dtype=np.float64)
        for k in range(self.n_components):
            mask = comp_idx == k
            cnt = int(np.sum(mask))
            if cnt > 0:
                chol = np.linalg.cholesky(self.covs[k])
                z = rng.standard_normal(size=(cnt, self.dim))
                out[mask] = self.means[k][None, :] + np.einsum("ni,ji->nj", z, chol)
        return out


def make_trp_cage_ensemble() -> GaussianMixture:
    """Realistic multimodal 2D Ramachandran conformational ensemble inspired by Trp-cage.

    Basins in dihedral radians (phi, psi) in [-pi, pi]^2:
      1. Right-handed alpha-helix: (-1.10, -0.75) rad (~ -63 deg, -43 deg), 50%
      2. Beta-sheet / extended:    (-2.05, +2.15) rad (~ -117 deg, +123 deg), 22%
      3. Polyproline-II / turn:    (-1.15, +2.20) rad (~ -66 deg, +126 deg), 14%
      4. Left-handed alpha_L:      (+1.05, +0.78) rad (~ +60 deg, +45 deg), 12%
      5. Smooth thermal coil floor: (-0.45, +0.45) rad (broad unfolded density), 2%
    """
    weights = np.array([0.50, 0.22, 0.14, 0.12, 0.02], dtype=np.float64)
    means = np.array(
        [
            [-1.10, -0.75],
            [-2.05, 2.15],
            [-1.15, 2.20],
            [1.05, 0.78],
            [-0.45, 0.45],
        ],
        dtype=np.float64,
    )
    covs = np.array(
        [
            [[0.040, -0.012], [-0.012, 0.036]],
            [[0.060, -0.015], [-0.015, 0.055]],
            [[0.050, 0.008], [0.008, 0.050]],
            [[0.035, -0.007], [-0.007, 0.035]],
            [[2.400, 0.000], [0.000, 2.400]],
        ],
        dtype=np.float64,
    )
    labels = ("alpha_helix", "beta_sheet", "ppii_turn", "left_handed_alphaL", "thermal_coil")
    return GaussianMixture(weights=weights, means=means, covs=covs, labels=labels)


def make_1d_bimodal_ensemble() -> GaussianMixture:
    """Asymmetric 1D multimodal ensemble for exact 1D jump-process validation."""
    weights = np.array([0.58, 0.39, 0.03], dtype=np.float64)
    means = np.array([[-1.45], [1.65], [0.0]], dtype=np.float64)
    covs = np.array([[[0.08]], [[0.11]], [[2.20]]], dtype=np.float64)
    labels = ("mode_left", "mode_right", "thermal_floor")
    return GaussianMixture(weights=weights, means=means, covs=covs, labels=labels)


def _eval_gmm_density_and_dt(
    points: np.ndarray,
    cell_volume: float,
    weights: np.ndarray,
    means: np.ndarray,
    dmeans_dt: np.ndarray,
    covs: np.ndarray,
    dcovs_dt: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact grid-normalized GMM density p_t(x) and exact dp_t(x)/dt.

    Avoids Apple Silicon BLAS matmul warnings by using explicit einsum/sum contractions.
    """
    n_pts, dim = points.shape
    p = np.zeros(n_pts, dtype=np.float64)
    dp = np.zeros(n_pts, dtype=np.float64)
    two_pi_d = (2.0 * math.pi) ** dim

    for k in range(weights.shape[0]):
        if dim == 2:
            c00 = float(covs[k, 0, 0])
            c01 = float(covs[k, 0, 1])
            c10 = float(covs[k, 1, 0])
            c11 = float(covs[k, 1, 1])
            det_c = c00 * c11 - c01 * c10
            inv_det = 1.0 / det_c
            i00 = c11 * inv_det
            i01 = -c01 * inv_det
            i10 = -c10 * inv_det
            i11 = c00 * inv_det

            dx = points[:, 0] - float(means[k, 0])
            dy = points[:, 1] - float(means[k, 1])
            idx = dx * i00 + dy * i10
            idy = dx * i01 + dy * i11
            quad = dx * idx + dy * idy
            norm = 1.0 / math.sqrt(two_pi_d * det_c)
            pk = weights[k] * norm * np.exp(-0.5 * quad)

            d00 = float(dcovs_dt[k, 0, 0])
            d01 = float(dcovs_dt[k, 0, 1])
            d10 = float(dcovs_dt[k, 1, 0])
            d11 = float(dcovs_dt[k, 1, 1])
            tr_term = -0.5 * (i00 * d00 + i01 * d10 + i10 * d01 + i11 * d11)
            mean_term = idx * float(dmeans_dt[k, 0]) + idy * float(dmeans_dt[k, 1])
            cov_term = 0.5 * (
                idx * (d00 * idx + d01 * idy) + idy * (d10 * idx + d11 * idy)
            )
            p += pk
            dp += pk * (tr_term + mean_term + cov_term)
        else:
            diff = points - means[k][None, :]
            inv_c = np.linalg.inv(covs[k])
            det_c = float(np.linalg.det(covs[k]))
            inv_diff = np.einsum("ni,ij->nj", diff, inv_c)
            quad = np.sum(diff * inv_diff, axis=1)
            norm = 1.0 / math.sqrt(two_pi_d * det_c)
            pk = weights[k] * norm * np.exp(-0.5 * quad)

            tr_term = -0.5 * float(np.einsum("ij,ji->", inv_c, dcovs_dt[k]))
            mean_term = np.sum(inv_diff * dmeans_dt[k][None, :], axis=1)
            cov_term = 0.5 * np.einsum("ni,ij,nj->n", inv_diff, dcovs_dt[k], inv_diff)

            p += pk
            dp += pk * (tr_term + mean_term + cov_term)

    # Exact quotient rule for grid renormalization: p_norm = p / Z
    z = float(np.sum(p) * cell_volume)
    dz = float(np.sum(dp) * cell_volume)
    p_norm = p / z
    dp_norm = (dp - p_norm * dz) / z
    return p_norm, dp_norm


@dataclass
class JumpProcessProfile:
    """Complete model-agnostic jump-process decomposition of a density trajectory.

    Implements arXiv:2612.18355 ("Not How Much, but Where"):
      - Temporal score s_t(x) = d/dt log p_t(x) (Eq. 16)
      - Positive / negative splits s_t^+, s_t^- (Eq. 22-23)
      - Conservation integral int p_t s_t dx == 0 (Eq. 20)
      - Activity rates A^+(t) == A^-(t) == A(t) (Eq. 30)
      - Source/destination jump distributions rho_t^-, rho_t^+ (Eq. 31-32)
      - Log-density discrepancy g_t(x) = log(p_t(x) / p_data(x)) (Eq. 53)
      - Effectiveness G(t) = E_{rho_t^-}[g_t] - E_{rho_t^+}[g_t] and
        exact KL rate factorization d/dt D_KL(p_t || p_data) == -A(t) * G(t) (Eq. 1, §III.5-III.6)
    """

    name: str
    t_grid: np.ndarray
    p_traj: np.ndarray
    p_data: np.ndarray
    cell_volume: float
    s_t: np.ndarray
    s_pos: np.ndarray
    s_neg: np.ndarray
    conservation_residual: np.ndarray
    A_pos: np.ndarray
    A_neg: np.ndarray
    A: np.ndarray
    rho_neg: np.ndarray
    rho_pos: np.ndarray
    g_t: np.ndarray
    kl: np.ndarray
    dkl_dt_analytic: np.ndarray
    dkl_dt_numeric: np.ndarray
    G: np.ndarray
    W: np.ndarray
    kl_rate_product: np.ndarray
    tv_distance: float

    def effective_window(self, mass_fraction: float = 0.80) -> Tuple[float, float]:
        """Return central interval [t_lo, t_hi] holding `mass_fraction` of int W(t) dt."""
        if not (0.0 < mass_fraction < 1.0):
            raise ValueError("mass_fraction must be in (0, 1).")
        dt = np.diff(self.t_grid)
        cdf = np.zeros_like(self.t_grid)
        cdf[1:] = np.cumsum(0.5 * (self.W[:-1] + self.W[1:]) * dt)
        total = float(cdf[-1])
        if total <= 0.0:
            return float(self.t_grid[0]), float(self.t_grid[-1])
        cdf /= total
        tail = 0.5 * (1.0 - mass_fraction)
        t_lo = float(np.interp(tail, cdf, self.t_grid))
        t_hi = float(np.interp(1.0 - tail, cdf, self.t_grid))
        return t_lo, t_hi

    def summary(self) -> Dict[str, object]:
        """Return JSON-serializable summary metrics for this trajectory."""
        max_cons = float(np.max(np.abs(self.conservation_residual)))
        max_bal = float(np.max(np.abs(self.A_pos - self.A_neg)))
        max_exact_err = float(np.max(np.abs(self.dkl_dt_analytic - self.kl_rate_product)))
        denom = max(float(np.max(np.abs(self.dkl_dt_numeric))), 1e-12)
        num_rel_err = float(np.max(np.abs(self.dkl_dt_numeric - self.kl_rate_product)) / denom)

        kl_initial = float(self.kl[0])
        kl_final = float(self.kl[-1])
        kl_drop = kl_initial - kl_final
        integrated_ag = float(np.trapezoid(self.A * self.G, self.t_grid))
        integrated_w = float(np.trapezoid(self.W, self.t_grid))
        total_activity = float(np.trapezoid(self.A, self.t_grid))
        excess_ratio = total_activity / max(self.tv_distance, 1e-12)
        mean_eff = integrated_ag / max(total_activity, 1e-12)
        int_rel_err = abs(kl_drop - integrated_ag) / max(abs(kl_drop), 1e-12)

        idx_a = int(np.argmax(self.A))
        idx_g = int(np.argmax(self.G))
        idx_w = int(np.argmax(self.W))
        win_lo, win_hi = self.effective_window(0.80)

        return {
            "name": self.name,
            "kl_initial": kl_initial,
            "kl_final": kl_final,
            "kl_drop": kl_drop,
            "integrated_ag": integrated_ag,
            "integrated_power_w": integrated_w,
            "integral_kl_rel_error": int_rel_err,
            "max_conservation_error": max_cons,
            "max_activity_balance_error": max_bal,
            "max_factorization_abs_error": max_exact_err,
            "numeric_factorization_rel_error": num_rel_err,
            "tv_distance": float(self.tv_distance),
            "total_activity": total_activity,
            "excess_transport_ratio": excess_ratio,
            "mean_effectiveness": mean_eff,
            "peak_activity": float(self.A[idx_a]),
            "peak_effectiveness": float(self.G[idx_g]),
            "peak_power_w": float(self.W[idx_w]),
            "t_peak_activity": float(self.t_grid[idx_a]),
            "t_peak_effectiveness": float(self.t_grid[idx_g]),
            "t_peak_power": float(self.t_grid[idx_w]),
            "effective_window_80": [win_lo, win_hi],
            "has_negative_effectiveness": bool(np.min(self.G) < -1e-6),
            "min_effectiveness": float(np.min(self.G)),
        }


def profile_trajectory(
    t_grid: np.ndarray,
    p_traj: np.ndarray,
    p_data: np.ndarray,
    cell_volume: float,
    dp_dt_traj: Optional[np.ndarray] = None,
    name: str = "custom",
    derivative_method: str = "spline",
    activity_tol: float = 1e-12,
    density_floor: float = 1e-300,
) -> JumpProcessProfile:
    """Profile any 1D or 2D marginal density trajectory under the jump-process KL theory.

    Parameters
    ----------
    t_grid : ndarray of shape (T,)
        Strictly increasing time grid (typically in [0, 1]).
    p_traj : ndarray of shape (T, *spatial_shape)
        Non-negative marginal density trajectory on the spatial grid.
    p_data : ndarray of shape (*spatial_shape,)
        Strictly positive target density on the same spatial grid.
    cell_volume : float
        Spatial quadrature measure (dx for 1D, dx * dy for 2D).
    dp_dt_traj : optional ndarray of shape (T, *spatial_shape)
        Exact analytical time derivative dp_t/dt if available. When omitted, estimated
        model-agnostically from `p_traj` via cubic spline or 2nd-order finite differences.
    name : str
        Identifier for the profiled trajectory/family.
    derivative_method : {"spline", "gradient"}
        Numerical time-differentiation scheme used when `dp_dt_traj` is None.
    activity_tol : float
        Threshold below which A(t) is treated as zero (stationary point).
    density_floor : float
        Minimum positive guard for safe division/logarithm.
    """
    t = np.asarray(t_grid, dtype=np.float64)
    if t.ndim != 1 or t.shape[0] < 4 or np.any(np.diff(t) <= 0.0):
        raise ValueError("t_grid must be 1D, strictly increasing, with at least 4 points.")

    p_raw = np.asarray(p_traj, dtype=np.float64)
    p_target_raw = np.asarray(p_data, dtype=np.float64)
    if p_raw.ndim < 2 or p_raw.shape[0] != t.shape[0]:
        raise ValueError("p_traj must have shape (T, *spatial_shape).")
    spatial_shape = p_raw.shape[1:]
    if p_target_raw.shape != spatial_shape:
        raise ValueError("p_data shape must match spatial_shape of p_traj.")
    if cell_volume <= 0.0:
        raise ValueError("cell_volume must be strictly positive.")

    n_t = t.shape[0]
    p_flat = np.maximum(p_raw.reshape(n_t, -1), 0.0)
    z_p = np.sum(p_flat, axis=1, keepdims=True) * cell_volume
    if np.any(z_p <= 0.0):
        raise ValueError("Each p_t slice must have strictly positive total mass.")
    p_flat = p_flat / z_p

    p_data_flat = np.maximum(p_target_raw.reshape(-1), density_floor)
    p_data_flat = p_data_flat / (float(np.sum(p_data_flat)) * cell_volume)

    if dp_dt_traj is not None:
        dp_arr = np.asarray(dp_dt_traj, dtype=np.float64)
        if dp_arr.shape != p_raw.shape:
            raise ValueError("dp_dt_traj must have the exact same shape as p_traj.")
        dp_flat = dp_arr.reshape(n_t, -1)
    else:
        if derivative_method == "spline":
            cs_p = CubicSpline(t, p_flat, axis=0)
            dp_flat = cs_p.derivative()(t)
        elif derivative_method == "gradient":
            dp_flat = np.gradient(p_flat, t, axis=0, edge_order=2)
        else:
            raise ValueError(f"Unknown derivative_method: {derivative_method!r}")

    p_safe = np.maximum(p_flat, density_floor)

    # Eq. 16: Temporal score s_t(x) = d/dt log p_t(x) = (dp_t/dt) / p_t(x)
    s_t_flat = dp_flat / p_safe

    # Eq. 22-23: Positive and negative score splits
    s_pos_flat = np.maximum(s_t_flat, 0.0)
    s_neg_flat = np.maximum(-s_t_flat, 0.0)

    # Eq. 20: Probability conservation residual int p_t(x) s_t(x) dx == 0
    cons_res = np.sum(p_flat * s_t_flat, axis=1) * cell_volume

    # Eq. 30: Gain and loss activity rates A^+(t) == A^-(t) == A(t)
    a_pos = np.sum(p_flat * s_pos_flat, axis=1) * cell_volume
    a_neg = np.sum(p_flat * s_neg_flat, axis=1) * cell_volume
    activity = 0.5 * (a_pos + a_neg)

    # Eq. 31-32: Normalized source (rho^-) and destination (rho^+) jump distributions
    rho_neg_flat = np.zeros_like(p_flat)
    rho_pos_flat = np.zeros_like(p_flat)
    active_mask = activity > activity_tol
    if np.any(active_mask):
        rho_neg_flat[active_mask] = (
            p_flat[active_mask] * s_neg_flat[active_mask]
        ) / a_neg[active_mask, None]
        rho_pos_flat[active_mask] = (
            p_flat[active_mask] * s_pos_flat[active_mask]
        ) / a_pos[active_mask, None]

    # Eq. 53: Log-density discrepancy g_t(x) = log(p_t(x) / p_data(x))
    g_t_flat = np.log(p_safe / p_data_flat[None, :])

    # KL divergence D_KL(p_t || p_data) and independent numerical d/dt D_KL
    kl = np.sum(p_flat * g_t_flat, axis=1) * cell_volume
    dkl_dt_analytic = np.sum(dp_flat * g_t_flat, axis=1) * cell_volume
    dkl_dt_numeric = CubicSpline(t, kl).derivative()(t)

    # Eq. 1 & §III.5-III.6: Effectiveness G(t) = E_{rho_t^-}[g_t] - E_{rho_t^+}[g_t]
    g_eff = np.zeros(n_t, dtype=np.float64)
    if np.any(active_mask):
        e_neg = np.sum(rho_neg_flat[active_mask] * g_t_flat[active_mask], axis=1) * cell_volume
        e_pos = np.sum(rho_pos_flat[active_mask] * g_t_flat[active_mask], axis=1) * cell_volume
        g_eff[active_mask] = e_neg - e_pos

    kl_rate_product = -activity * g_eff
    power_w = activity * np.maximum(g_eff, 0.0)
    tv_distance = 0.5 * float(np.sum(np.abs(p_data_flat - p_flat[0])) * cell_volume)

    return JumpProcessProfile(
        name=name,
        t_grid=t,
        p_traj=p_flat.reshape((n_t,) + spatial_shape),
        p_data=p_data_flat.reshape(spatial_shape),
        cell_volume=float(cell_volume),
        s_t=s_t_flat.reshape((n_t,) + spatial_shape),
        s_pos=s_pos_flat.reshape((n_t,) + spatial_shape),
        s_neg=s_neg_flat.reshape((n_t,) + spatial_shape),
        conservation_residual=cons_res,
        A_pos=a_pos,
        A_neg=a_neg,
        A=activity,
        rho_neg=rho_neg_flat.reshape((n_t,) + spatial_shape),
        rho_pos=rho_pos_flat.reshape((n_t,) + spatial_shape),
        g_t=g_t_flat.reshape((n_t,) + spatial_shape),
        kl=kl,
        dkl_dt_analytic=dkl_dt_analytic,
        dkl_dt_numeric=dkl_dt_numeric,
        G=g_eff,
        W=power_w,
        kl_rate_product=kl_rate_product,
        tv_distance=tv_distance,
    )


# ---------------------------------------------------------------------------
# Four Generative Probability Path Families
# ---------------------------------------------------------------------------


class GenerativePath:
    """Abstract base class for continuous-time generative probability paths p_t(x)."""

    name: str = "base"

    def __init__(self, target: GaussianMixture, sigma0: float = 2.0) -> None:
        if sigma0 <= 0.0:
            raise ValueError("Prior standard deviation sigma0 must be strictly positive.")
        self.target = target
        self.sigma0 = float(sigma0)

    def sample_prior(self, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Draw i.i.d. prior samples Z ~ N(0, sigma0^2 I)."""
        return rng.normal(0.0, self.sigma0, size=(n_samples, self.target.dim))

    def prior_grid_density(self, grid: GridSpec) -> np.ndarray:
        """Evaluate normalized Gaussian prior p_0 on `grid`."""
        d = self.target.dim
        prior = GaussianMixture(
            weights=np.array([1.0], dtype=np.float64),
            means=np.zeros((1, d), dtype=np.float64),
            covs=np.array([np.eye(d, dtype=np.float64) * (self.sigma0 ** 2)], dtype=np.float64),
            labels=("prior",),
        )
        return prior.grid_density(grid)

    def marginal_trajectory(
        self,
        grid: GridSpec,
        t_grid: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (p_traj, dp_dt_traj) of shape (T, *grid.shape) on `grid`."""
        raise NotImplementedError

    def profile(
        self,
        grid: GridSpec,
        t_grid: np.ndarray,
        use_analytic_dt: bool = True,
    ) -> JumpProcessProfile:
        """Generate the marginal trajectory and return its JumpProcessProfile."""
        p_traj, dp_dt = self.marginal_trajectory(grid, t_grid)
        p_data = self.target.grid_density(grid)
        return profile_trajectory(
            t_grid=t_grid,
            p_traj=p_traj,
            p_data=p_data,
            cell_volume=grid.cell_volume,
            dp_dt_traj=dp_dt if use_analytic_dt else None,
            name=self.name,
        )


class LinearGaussianInterpolantPath(GenerativePath):
    """Gaussian-mixture marginal path X_t = a(t) X_data + b(t) Z, Z ~ N(0, sigma0^2 I).

    Provides exact analytical marginal density p_t(x), exact dp_t(x)/dt,
    exact marginal Probability Flow ODE velocity v_t(x), and exact score grad log p_t(x)
    with zero 0/0 singularities at t=0 or t=1.
    """

    def schedule_coeffs(self, t: float) -> Tuple[float, float, float, float]:
        """Return (a(t), da/dt, b^2(t), d(b^2)/dt) at generative time t in [0, 1]."""
        raise NotImplementedError

    def marginal_trajectory(
        self,
        grid: GridSpec,
        t_grid: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        t_arr = np.asarray(t_grid, dtype=np.float64)
        n_t = t_arr.shape[0]
        d = self.target.dim
        eye_d = np.eye(d, dtype=np.float64)[None, :, :]
        var0 = self.sigma0 ** 2

        p_out = np.zeros((n_t, grid.n_points), dtype=np.float64)
        dp_out = np.zeros((n_t, grid.n_points), dtype=np.float64)
        for i, t_val in enumerate(t_arr):
            a, da, b2, db2 = self.schedule_coeffs(float(t_val))
            means_t = a * self.target.means
            dmeans_t = da * self.target.means
            covs_t = (a * a) * self.target.covs + b2 * var0 * eye_d
            dcovs_t = (2.0 * a * da) * self.target.covs + db2 * var0 * eye_d
            p_i, dp_i = _eval_gmm_density_and_dt(
                grid.points,
                grid.cell_volume,
                self.target.weights,
                means_t,
                dmeans_t,
                covs_t,
                dcovs_t,
            )
            p_out[i] = p_i
            dp_out[i] = dp_i

        return p_out.reshape((n_t,) + grid.shape), dp_out.reshape((n_t,) + grid.shape)

    def velocity_and_score(self, x: np.ndarray, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """Return exact PF-ODE velocity v_t(x) and Stein score grad_x log p_t(x).

        Satisfies the exact continuity equation dp_t/dt + div(p_t v_t) == 0 everywhere
        on [0, 1] without any division by b(t) as t -> 1.
        """
        pts = np.asarray(x, dtype=np.float64)
        batch, dim = pts.shape
        n_comp = self.target.n_components
        a, da, b2, db2 = self.schedule_coeffs(float(t))
        eye_d = np.eye(dim, dtype=np.float64)
        var0 = self.sigma0 ** 2
        two_pi_d = (2.0 * math.pi) ** dim

        log_p = np.zeros((batch, n_comp), dtype=np.float64)
        v_comp = np.zeros((batch, n_comp, dim), dtype=np.float64)
        s_comp = np.zeros((batch, n_comp, dim), dtype=np.float64)

        for k in range(n_comp):
            mu_t = a * self.target.means[k]
            dmu_t = da * self.target.means[k]
            cov_t = (a * a) * self.target.covs[k] + b2 * var0 * eye_d
            dcov_t = (2.0 * a * da) * self.target.covs[k] + db2 * var0 * eye_d

            if dim == 2:
                c00 = float(cov_t[0, 0])
                c01 = float(cov_t[0, 1])
                c10 = float(cov_t[1, 0])
                c11 = float(cov_t[1, 1])
                det_c = c00 * c11 - c01 * c10
                inv_det = 1.0 / det_c
                i00 = c11 * inv_det
                i01 = -c01 * inv_det
                i10 = -c10 * inv_det
                i11 = c00 * inv_det

                dx = pts[:, 0] - float(mu_t[0])
                dy = pts[:, 1] - float(mu_t[1])
                idx = dx * i00 + dy * i10
                idy = dx * i01 + dy * i11
                quad = dx * idx + dy * idy

                log_p[:, k] = (
                    math.log(float(self.target.weights[k]))
                    - 0.5 * math.log(two_pi_d * det_c)
                    - 0.5 * quad
                )
                d00 = float(dcov_t[0, 0])
                d01 = float(dcov_t[0, 1])
                d10 = float(dcov_t[1, 0])
                d11 = float(dcov_t[1, 1])
                # A_k = 0.5 * dcov_t @ inv_c
                a00 = 0.5 * (d00 * i00 + d01 * i10)
                a01 = 0.5 * (d00 * i01 + d01 * i11)
                a10 = 0.5 * (d10 * i00 + d11 * i10)
                a11 = 0.5 * (d10 * i01 + d11 * i11)
                v_comp[:, k, 0] = float(dmu_t[0]) + a00 * dx + a01 * dy
                v_comp[:, k, 1] = float(dmu_t[1]) + a10 * dx + a11 * dy
                s_comp[:, k, 0] = -idx
                s_comp[:, k, 1] = -idy
            else:
                inv_c = np.linalg.inv(cov_t)
                det_c = float(np.linalg.det(cov_t))
                diff = pts - mu_t[None, :]
                inv_diff = np.einsum("ni,ij->nj", diff, inv_c)
                quad = np.sum(diff * inv_diff, axis=1)

                log_p[:, k] = (
                    math.log(float(self.target.weights[k]))
                    - 0.5 * math.log(two_pi_d * det_c)
                    - 0.5 * quad
                )
                # Since cov_t and dcov_t share eigenbasis with covs[k],
                # A_k(t) = 0.5 * dcov_t @ inv_c satisfies the exact single-Gaussian continuity eq.
                a_mat = 0.5 * np.einsum("ij,jk->ik", dcov_t, inv_c)
                v_comp[:, k, :] = dmu_t[None, :] + np.einsum("ni,ji->nj", diff, a_mat)
                s_comp[:, k, :] = -inv_diff

        lmax = np.max(log_p, axis=1, keepdims=True)
        gamma = np.exp(log_p - lmax)
        gamma /= np.sum(gamma, axis=1, keepdims=True)

        vel = np.sum(gamma[:, :, None] * v_comp, axis=1)
        score = np.sum(gamma[:, :, None] * s_comp, axis=1)
        return vel, score


class DDPMPath(LinearGaussianInterpolantPath):
    """Family 1: Variance-Preserving DDPM (cosine or linear beta schedule).

    Generative time t in [0, 1] corresponds to reverse diffusion time tau = 1 - t:
      X_t = sqrt(alpha_bar(tau)) * X_data + sqrt(1 - alpha_bar(tau)) * Z.
    """

    def __init__(
        self,
        target: GaussianMixture,
        sigma0: float = 2.0,
        schedule: str = "cosine",
        s: float = 0.008,
        beta_min: float = 0.1,
        beta_max: float = 10.0,
    ) -> None:
        super().__init__(target=target, sigma0=sigma0)
        if schedule not in ("cosine", "linear"):
            raise ValueError("DDPM schedule must be 'cosine' or 'linear'.")
        self.schedule = schedule
        self.s = float(s)
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.name = f"DDPM ({schedule})"
        self._cos_c0 = math.cos((self.s / (1.0 + self.s)) * 0.5 * math.pi)

    def schedule_coeffs(self, t: float) -> Tuple[float, float, float, float]:
        tau = 1.0 - t
        if self.schedule == "cosine":
            arg = ((tau + self.s) / (1.0 + self.s)) * 0.5 * math.pi
            darg_dt = -(0.5 * math.pi) / (1.0 + self.s)
            a = math.cos(arg) / self._cos_c0
            da = (-math.sin(arg) * darg_dt) / self._cos_c0
            b2 = max(1.0 - a * a, 0.0)
            db2 = -2.0 * a * da
            return a, da, b2, db2

        # Linear VP-SDE schedule: beta(tau) = beta_min + tau * (beta_max - beta_min)
        log_abar = -(self.beta_min * tau + 0.5 * (self.beta_max - self.beta_min) * tau * tau)
        abar = math.exp(log_abar)
        dlog_dt = self.beta_min + (self.beta_max - self.beta_min) * tau
        dabar_dt = abar * dlog_dt
        a = math.sqrt(abar)
        da = 0.5 * dabar_dt / a
        b2 = max(1.0 - abar, 0.0)
        db2 = -dabar_dt
        return a, da, b2, db2


class RectifiedFlowPath(LinearGaussianInterpolantPath):
    """Family 2: Rectified Flow (RF) linear interpolation X_t = (1 - t) Z + t X_data."""

    def __init__(self, target: GaussianMixture, sigma0: float = 2.0) -> None:
        super().__init__(target=target, sigma0=sigma0)
        self.name = "Rectified Flow (RF)"

    def schedule_coeffs(self, t: float) -> Tuple[float, float, float, float]:
        om = 1.0 - t
        return t, 1.0, om * om, -2.0 * om


class DTMPath(LinearGaussianInterpolantPath):
    """Family 3: Difference Transition Matching (DTM).

    Models stochastic Markov difference transitions via linear signal interpolation
    a(t) = t paired with a Brownian-bridge-inflated variance profile
    b^2(t) = (1 - t)^2 * (1 + bridge_coeff * t), preserving intermediate covariance
    while converging smoothly (db^2/dt -> 0) as t -> 1.
    """

    def __init__(
        self,
        target: GaussianMixture,
        sigma0: float = 2.0,
        bridge_coeff: float = 2.0,
    ) -> None:
        super().__init__(target=target, sigma0=sigma0)
        if bridge_coeff < 0.0:
            raise ValueError("bridge_coeff must be non-negative.")
        self.bridge_coeff = float(bridge_coeff)
        self.name = "Difference Transition Matching (DTM)"

    def schedule_coeffs(self, t: float) -> Tuple[float, float, float, float]:
        om = 1.0 - t
        c = self.bridge_coeff
        b2 = (om * om) * (1.0 + c * t)
        db2 = -2.0 * om * (1.0 + c * t) + (om * om) * c
        return t, 1.0, b2, db2


class GeneratorMatchingPath(GenerativePath):
    """Family 4: Generator Matching (GM) stochastic jump-interpolant mixture.

    Convex Markov superposition of a continuous transport interpolant p_t^{flow}(x)
    and a non-local pure-jump teleportation mixture (1 - kappa(t)) p_0(x) + kappa(t) p_data(x):
      p_t^{GM}(x) = (1 - eta) p_t^{flow}(x) + eta [(1 - kappa(t)) p_0(x) + kappa(t) p_data(x)].

    Setting jump_weight=1.0 recovers the pure-jump convex mixture which saturates the
    theoretical Total Variation activity lower bound int_0^1 A(t) dt == TV(p_0, p_data).
    """

    def __init__(
        self,
        target: GaussianMixture,
        sigma0: float = 2.0,
        jump_weight: float = 0.50,
        jump_schedule: str = "smoothstep",
    ) -> None:
        super().__init__(target=target, sigma0=sigma0)
        if not (0.0 <= jump_weight <= 1.0):
            raise ValueError("jump_weight must lie in [0, 1].")
        if jump_schedule not in ("smoothstep", "linear"):
            raise ValueError("jump_schedule must be 'smoothstep' or 'linear'.")
        self.jump_weight = float(jump_weight)
        self.jump_schedule = jump_schedule
        self._flow = RectifiedFlowPath(target=target, sigma0=sigma0)
        if math.isclose(self.jump_weight, 1.0, abs_tol=1e-12):
            self.name = "Generator Matching (GM Pure-Jump)"
        else:
            self.name = f"Generator Matching (GM, eta={self.jump_weight:.2f})"

    def kappa_and_dt(self, t: float) -> Tuple[float, float]:
        if self.jump_schedule == "linear":
            return t, 1.0
        # Smoothstep kappa(t) = 3 t^2 - 2 t^3
        return 3.0 * t * t - 2.0 * t * t * t, 6.0 * t * (1.0 - t)

    def marginal_trajectory(
        self,
        grid: GridSpec,
        t_grid: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        t_arr = np.asarray(t_grid, dtype=np.float64)
        n_t = t_arr.shape[0]
        p0 = self.prior_grid_density(grid)
        p_data = self.target.grid_density(grid)
        eta = self.jump_weight

        if math.isclose(eta, 1.0, abs_tol=1e-12):
            p_flow = np.zeros((n_t,) + grid.shape, dtype=np.float64)
            dp_flow = np.zeros((n_t,) + grid.shape, dtype=np.float64)
        else:
            p_flow, dp_flow = self._flow.marginal_trajectory(grid, t_arr)

        p_out = np.zeros((n_t,) + grid.shape, dtype=np.float64)
        dp_out = np.zeros((n_t,) + grid.shape, dtype=np.float64)
        diff_p = p_data - p0

        for i, t_val in enumerate(t_arr):
            kappa, dkappa = self.kappa_and_dt(float(t_val))
            p_jump = (1.0 - kappa) * p0 + kappa * p_data
            dp_jump = dkappa * diff_p
            p_out[i] = (1.0 - eta) * p_flow[i] + eta * p_jump
            dp_out[i] = (1.0 - eta) * dp_flow[i] + eta * dp_jump

        return p_out, dp_out


def build_all_families(
    target: Optional[GaussianMixture] = None,
    sigma0: float = 2.0,
) -> Dict[str, GenerativePath]:
    """Construct all 4 generative probability path families (with cosine & linear DDPM)."""
    ensemble = target if target is not None else make_trp_cage_ensemble()
    return {
        "ddpm_cosine": DDPMPath(ensemble, sigma0=sigma0, schedule="cosine"),
        "ddpm_linear": DDPMPath(ensemble, sigma0=sigma0, schedule="linear"),
        "rectified_flow": RectifiedFlowPath(ensemble, sigma0=sigma0),
        "dtm": DTMPath(ensemble, sigma0=sigma0, bridge_coeff=2.0),
        "generator_matching": GeneratorMatchingPath(
            ensemble, sigma0=sigma0, jump_weight=0.50, jump_schedule="smoothstep"
        ),
    }
