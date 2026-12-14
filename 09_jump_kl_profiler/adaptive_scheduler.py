from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from jump_theory import (
    GaussianMixture,
    GridSpec,
    JumpProcessProfile,
    LinearGaussianInterpolantPath,
    make_ramachandran_grid,
)


def _cdf_inverse_knots(
    t_grid: np.ndarray,
    density: np.ndarray,
    n_steps: int,
) -> np.ndarray:
    """Invert the normalized cumulative density to allocate `n_steps` intervals on [t0, t1]."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1.")
    dens = np.maximum(np.asarray(density, dtype=np.float64), 0.0)
    dt = np.diff(t_grid)
    cdf = np.zeros_like(t_grid, dtype=np.float64)
    cdf[1:] = np.cumsum(0.5 * (dens[:-1] + dens[1:]) * dt)
    total = float(cdf[-1])
    if total <= 0.0:
        return np.linspace(float(t_grid[0]), float(t_grid[-1]), n_steps + 1, dtype=np.float64)
    cdf /= total
    u = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)
    knots = np.interp(u, cdf, t_grid)
    knots[0] = float(t_grid[0])
    knots[-1] = float(t_grid[-1])
    return knots


@dataclass
class EffectivenessScheduler:
    """Model-agnostic adaptive NFE step-budget allocator driven by W(t) = A(t) * max(G(t), 0).

    Allocates a fixed small step budget K across t in [t_0, t_1] using one of:
      - "uniform":           equal time steps dt = (t_1 - t_0) / K.
      - "activity":          activity-only density rho_A(t) = (A(t) / A_bar)^gamma + floor.
      - "effectiveness":     Pinsker-geodesic effectiveness speed derived strictly from
                             W(t) = A(t) * max(G(t), 0):
                               R_W(t) = int_t^1 W(u) du,
                               v_W(t) = W(t) / (2 * sqrt(R_W(t) + delta)),
                               rho_W(t) = (v_W(t) / v_W_bar)^gamma + floor.
                             Because D_KL(p_t || p_data) ~ c (1 - t)^2 near t = 1, raw W(t)
                             vanishes linearly as (1 - t), causing an O(1 / sqrt(K)) final
                             step under raw equidistribution. Passing to the Pinsker /
                             Fisher-Rao arc-length rate v_W(t) = -d/dt sqrt(R_W(t)) keeps the
                             step density O(1) into t = 1 while zeroing out early ineffective
                             transport where W(t) ~ 0.
      - "effectiveness_raw": ablation baseline using raw (W(t) / W_bar)^gamma + floor.
    """

    t_grid: np.ndarray
    A: np.ndarray
    G: np.ndarray
    W: np.ndarray
    gamma: float = 0.5
    floor_frac: float = 0.15
    pinsker_reg: float = 5e-3

    @classmethod
    def from_profile(
        cls,
        profile: JumpProcessProfile,
        gamma: float = 0.5,
        floor_frac: float = 0.15,
        pinsker_reg: float = 5e-3,
    ) -> "EffectivenessScheduler":
        """Construct scheduler directly from any JumpProcessProfile."""
        return cls(
            t_grid=np.asarray(profile.t_grid, dtype=np.float64).copy(),
            A=np.asarray(profile.A, dtype=np.float64).copy(),
            G=np.asarray(profile.G, dtype=np.float64).copy(),
            W=np.asarray(profile.W, dtype=np.float64).copy(),
            gamma=float(gamma),
            floor_frac=float(floor_frac),
            pinsker_reg=float(pinsker_reg),
        )

    def pinsker_effectiveness_speed(self) -> np.ndarray:
        """Compute v_W(t) = W(t) / (2 * sqrt(R_W(t) + delta)) purely from W(t)."""
        w_pos = np.maximum(self.W, 0.0)
        dt = np.diff(self.t_grid)
        cum = np.zeros_like(self.t_grid, dtype=np.float64)
        cum[1:] = np.cumsum(0.5 * (w_pos[:-1] + w_pos[1:]) * dt)
        total_w = float(cum[-1])
        if total_w <= 0.0:
            return np.ones_like(self.t_grid, dtype=np.float64)
        rem = np.maximum(total_w - cum, 0.0)
        delta = self.pinsker_reg * total_w
        return w_pos / (2.0 * np.sqrt(rem + delta))

    def step_density(self, strategy: str = "effectiveness") -> np.ndarray:
        """Return unnormalized step allocation density rho(t) for the chosen strategy."""
        if strategy == "uniform":
            return np.ones_like(self.t_grid, dtype=np.float64)
        if strategy == "activity":
            base = np.maximum(self.A, 0.0)
        elif strategy == "effectiveness":
            base = self.pinsker_effectiveness_speed()
        elif strategy == "effectiveness_raw":
            base = np.maximum(self.W, 0.0)
        else:
            raise ValueError(
                f"Unknown strategy {strategy!r}; choose 'uniform', 'activity', "
                "'effectiveness', or 'effectiveness_raw'."
            )

        mean_val = float(np.trapezoid(base, self.t_grid)) / max(
            float(self.t_grid[-1] - self.t_grid[0]), 1e-12
        )
        if mean_val <= 0.0:
            return np.ones_like(self.t_grid, dtype=np.float64)
        return (base / mean_val) ** self.gamma + self.floor_frac

    def allocate(self, n_steps: int, strategy: str = "effectiveness") -> np.ndarray:
        """Return strictly increasing time schedule of length (n_steps + 1) on [t0, t1]."""
        if strategy == "uniform":
            return np.linspace(
                float(self.t_grid[0]), float(self.t_grid[-1]), n_steps + 1, dtype=np.float64
            )
        dens = self.step_density(strategy=strategy)
        return _cdf_inverse_knots(self.t_grid, dens, n_steps=n_steps)

    def effective_window(self, mass_fraction: float = 0.80) -> Tuple[float, float]:
        """Central interval [t_lo, t_hi] holding `mass_fraction` of int W(t) dt."""
        w_pos = np.maximum(self.W, 0.0)
        dt = np.diff(self.t_grid)
        cdf = np.zeros_like(self.t_grid, dtype=np.float64)
        cdf[1:] = np.cumsum(0.5 * (w_pos[:-1] + w_pos[1:]) * dt)
        total = float(cdf[-1])
        if total <= 0.0:
            return float(self.t_grid[0]), float(self.t_grid[-1])
        cdf /= total
        tail = 0.5 * (1.0 - mass_fraction)
        return (
            float(np.interp(tail, cdf, self.t_grid)),
            float(np.interp(1.0 - tail, cdf, self.t_grid)),
        )

    def step_allocation_stats(
        self,
        ts: np.ndarray,
        mass_fraction: float = 0.80,
    ) -> Dict[str, float]:
        """Measure how strongly `ts` concentrates step midpoints into the effectiveness window."""
        t_lo, t_hi = self.effective_window(mass_fraction=mass_fraction)
        dts = np.diff(ts)
        mids = 0.5 * (ts[:-1] + ts[1:])
        in_window = float(np.mean((mids >= t_lo) & (mids <= t_hi)))
        window_width = max(t_hi - t_lo, 1e-12)
        return {
            "n_steps": int(len(dts)),
            "window_t_lo": t_lo,
            "window_t_hi": t_hi,
            "fraction_steps_in_window": in_window,
            "window_concentration_gain": in_window / window_width,
            "dt_min": float(np.min(dts)),
            "dt_max": float(np.max(dts)),
        }


# ---------------------------------------------------------------------------
# Exact Particle ODE & Reverse-SDE Samplers
# ---------------------------------------------------------------------------


def sample_ode_euler(
    path: LinearGaussianInterpolantPath,
    ts: np.ndarray,
    x0: np.ndarray,
) -> np.ndarray:
    """Integrate the exact Probability Flow ODE dx/dt = v_t(x) using Euler's method (1 NFE/step)."""
    x = np.asarray(x0, dtype=np.float64).copy()
    for k in range(len(ts) - 1):
        t0 = float(ts[k])
        dt = float(ts[k + 1] - ts[k])
        v0, _ = path.velocity_and_score(x, t0)
        x = x + dt * v0
    return x


def sample_ode_heun(
    path: LinearGaussianInterpolantPath,
    ts: np.ndarray,
    x0: np.ndarray,
) -> np.ndarray:
    """Integrate the exact Probability Flow ODE dx/dt = v_t(x) using 2nd-order Heun's method."""
    x = np.asarray(x0, dtype=np.float64).copy()
    for k in range(len(ts) - 1):
        t0 = float(ts[k])
        t1 = float(ts[k + 1])
        dt = t1 - t0
        v0, _ = path.velocity_and_score(x, t0)
        x_pred = x + dt * v0
        v1, _ = path.velocity_and_score(x_pred, t1)
        x = x + 0.5 * dt * (v0 + v1)
    return x


def sample_reverse_sde(
    path: LinearGaussianInterpolantPath,
    ts: np.ndarray,
    x0: np.ndarray,
    rng: np.random.Generator,
    diffusion_coeff: float = 0.25,
) -> np.ndarray:
    """Integrate the exact marginal-preserving Reverse SDE via Euler-Maruyama.

    dX_t = [v_t(X_t) + 0.5 * g(t)^2 * grad log p_t(X_t)] dt + g(t) dW_t,
    with g(t) = diffusion_coeff * sqrt(b^2(t)), which leaves marginal p_t(x) invariant.
    """
    x = np.asarray(x0, dtype=np.float64).copy()
    for k in range(len(ts) - 1):
        t0 = float(ts[k])
        dt = float(ts[k + 1] - ts[k])
        _, _, b2, _ = path.schedule_coeffs(t0)
        v0, score0 = path.velocity_and_score(x, t0)
        g_t = diffusion_coeff * math.sqrt(max(b2, 0.0))
        drift = v0 + 0.5 * (g_t * g_t) * score0
        noise = g_t * math.sqrt(dt) * rng.standard_normal(size=x.shape)
        x = x + dt * drift + noise
    return x


def evaluate_particle_samples(
    samples: np.ndarray,
    eval_grid: GridSpec,
    target_density: np.ndarray,
    target_mixture: Optional[GaussianMixture] = None,
    smoothing: float = 1e-4,
) -> Dict[str, float]:
    """Evaluate empirical 1D/2D particle samples against target density on `eval_grid`."""
    pts = np.asarray(samples, dtype=np.float64)
    p_target = np.asarray(target_density, dtype=np.float64).reshape(-1)
    p_target = p_target / (float(np.sum(p_target)) * eval_grid.cell_volume)

    if eval_grid.ndim == 2:
        hist, _, _ = np.histogram2d(
            pts[:, 0], pts[:, 1], bins=[eval_grid.edges[0], eval_grid.edges[1]]
        )
        counts = hist.reshape(-1)
    elif eval_grid.ndim == 1:
        hist, _ = np.histogram(pts[:, 0], bins=eval_grid.edges[0])
        counts = hist.reshape(-1)
    else:
        raise ValueError("eval_grid must be 1D or 2D.")

    n_bins = counts.shape[0]
    in_bounds_frac = float(np.sum(counts)) / max(float(pts.shape[0]), 1.0)
    p_hat = (counts + smoothing) / (float(np.sum(counts)) + smoothing * n_bins) / eval_grid.cell_volume

    l1_error = float(np.sum(np.abs(p_hat - p_target)) * eval_grid.cell_volume)
    tv_error = 0.5 * l1_error
    kl_div = float(
        np.sum(p_hat * np.log(np.maximum(p_hat, 1e-300) / np.maximum(p_target, 1e-300)))
        * eval_grid.cell_volume
    )

    metrics: Dict[str, float] = {
        "kl_divergence": kl_div,
        "l1_error": l1_error,
        "tv_error": tv_error,
        "in_bounds_fraction": in_bounds_frac,
    }

    if target_mixture is not None:
        # Soft posterior assignment of generated samples to true conformational basins
        n_comp = target_mixture.n_components
        dim = target_mixture.dim
        two_pi_d = (2.0 * math.pi) ** dim
        log_resp = np.zeros((pts.shape[0], n_comp), dtype=np.float64)
        for k in range(n_comp):
            diff = pts - target_mixture.means[k][None, :]
            inv_c = np.linalg.inv(target_mixture.covs[k])
            det_c = float(np.linalg.det(target_mixture.covs[k]))
            inv_diff = np.einsum("ni,ij->nj", diff, inv_c)
            quad = np.sum(diff * inv_diff, axis=1)
            log_resp[:, k] = (
                math.log(float(target_mixture.weights[k]))
                - 0.5 * math.log(two_pi_d * det_c)
                - 0.5 * quad
            )
        lmax = np.max(log_resp, axis=1, keepdims=True)
        resp = np.exp(log_resp - lmax)
        resp /= np.sum(resp, axis=1, keepdims=True)
        emp_weights = np.mean(resp, axis=0)
        metrics["basin_weight_l1"] = float(np.sum(np.abs(emp_weights - target_mixture.weights)))

    return metrics


def benchmark_path_schedulers(
    path: LinearGaussianInterpolantPath,
    profile: JumpProcessProfile,
    eval_grid: Optional[GridSpec] = None,
    step_budgets: Sequence[int] = (8, 12, 16),
    solvers: Sequence[str] = ("euler", "heun", "sde"),
    n_particles: int = 8000,
    seed: int = 42,
    gamma: float = 0.5,
    floor_frac: float = 0.15,
    diffusion_coeff: float = 0.25,
) -> Dict[str, Any]:
    """Benchmark Uniform vs Activity-Weighted A(t) vs Effectiveness-Weighted W(t) schedules.

    Uses the exact same prior particle draw `x0` across all schedules for paired variance reduction,
    and reports Monte Carlo target floor alongside KL, L1, and NFE reduction metrics.
    """
    grid_e = eval_grid if eval_grid is not None else make_ramachandran_grid(n=36)
    target_density = path.target.grid_density(grid_e)
    scheduler = EffectivenessScheduler.from_profile(
        profile, gamma=gamma, floor_frac=floor_frac
    )

    rng_init = np.random.default_rng(seed)
    x0 = path.sample_prior(n_particles, rng_init)
    x_true = path.target.sample(n_particles, np.random.default_rng(seed + 1))
    mc_floor = evaluate_particle_samples(x_true, grid_e, target_density, path.target)

    strategies = ("uniform", "activity", "effectiveness")
    results_by_solver: Dict[str, Dict[str, Any]] = {}

    for solver in solvers:
        solver_entries: Dict[str, Any] = {}
        for k_steps in step_budgets:
            budget_entry: Dict[str, Any] = {}
            for strat in strategies:
                ts = scheduler.allocate(k_steps, strategy=strat)
                if solver == "euler":
                    samples = sample_ode_euler(path, ts, x0)
                elif solver == "heun":
                    samples = sample_ode_heun(path, ts, x0)
                elif solver == "sde":
                    samples = sample_reverse_sde(
                        path,
                        ts,
                        x0,
                        rng=np.random.default_rng(seed + 100 + k_steps),
                        diffusion_coeff=diffusion_coeff,
                    )
                else:
                    raise ValueError(f"Unknown solver: {solver!r}")

                eval_metrics = evaluate_particle_samples(
                    samples, grid_e, target_density, path.target
                )
                alloc_stats = scheduler.step_allocation_stats(ts)
                budget_entry[strat] = {
                    **eval_metrics,
                    "fraction_steps_in_window": alloc_stats["fraction_steps_in_window"],
                    "dt_min": alloc_stats["dt_min"],
                    "dt_max": alloc_stats["dt_max"],
                }

            kl_uni = budget_entry["uniform"]["kl_divergence"]
            kl_act = budget_entry["activity"]["kl_divergence"]
            kl_eff = budget_entry["effectiveness"]["kl_divergence"]
            l1_uni = budget_entry["uniform"]["l1_error"]
            l1_act = budget_entry["activity"]["l1_error"]
            l1_eff = budget_entry["effectiveness"]["l1_error"]

            budget_entry["kl_reduction_vs_uniform_pct"] = (
                100.0 * (kl_uni - kl_eff) / max(kl_uni, 1e-12)
            )
            budget_entry["kl_reduction_vs_activity_pct"] = (
                100.0 * (kl_act - kl_eff) / max(kl_act, 1e-12)
            )
            budget_entry["l1_reduction_vs_uniform_pct"] = (
                100.0 * (l1_uni - l1_eff) / max(l1_uni, 1e-12)
            )
            budget_entry["l1_reduction_vs_activity_pct"] = (
                100.0 * (l1_act - l1_eff) / max(l1_act, 1e-12)
            )
            solver_entries[f"K={k_steps}"] = budget_entry

        # Check NFE savings: smallest K where Effectiveness matches/beats Uniform at largest K
        k_max = max(step_budgets)
        uni_best_kl = solver_entries[f"K={k_max}"]["uniform"]["kl_divergence"]
        eff_matching_k: Optional[int] = None
        for k_steps in sorted(step_budgets):
            if solver_entries[f"K={k_steps}"]["effectiveness"]["kl_divergence"] <= uni_best_kl:
                eff_matching_k = int(k_steps)
                break
        solver_entries["nfe_savings_vs_uniform_max_k"] = {
            "uniform_k": int(k_max),
            "uniform_kl": float(uni_best_kl),
            "effectiveness_matching_k": eff_matching_k,
            "nfe_speedup": (
                float(k_max) / float(eff_matching_k) if eff_matching_k is not None else 1.0
            ),
        }
        results_by_solver[solver] = solver_entries

    return {
        "path_name": path.name,
        "n_particles": int(n_particles),
        "step_budgets": [int(k) for k in step_budgets],
        "mc_target_floor": mc_floor,
        "effective_window_80": list(scheduler.effective_window(0.80)),
        "solvers": results_by_solver,
    }
