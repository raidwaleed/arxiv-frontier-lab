from __future__ import annotations

import time
from typing import Any, Callable, Dict, List

import numpy as np

from .bol import (
    BOLAdapt,
    BOLAdaptDiv,
    BOLDiv,
    BaseBatchOptimizer,
    CompositeFeatureMap,
    DomainPriorFeatureMap,
    FeatureMap,
    KrigingBelieverGPBO,
    RandomFourierFeatureMap,
    RandomSearchOptimizer,
    StereographicPolyFeatureMap,
    VanillaBOL,
    pairwise_cosine_stats,
)


def batch_pairwise_distance(X_batch: np.ndarray) -> float:
    """Mean pairwise Euclidean distance between candidates in a selected batch."""
    q = X_batch.shape[0]
    if q < 2:
        return 0.0
    diff = X_batch[:, None, :] - X_batch[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    iu = np.triu_indices(q, k=1)
    return float(np.mean(dists[iu]))


def make_high_d_multimodal_problem(
    n_candidates: int = 4000,
    dim: int = 24,
    n_modes: int = 16,
    noise_std: float = 0.25,
    seed: int = 42,
) -> Dict[str, Any]:
    """Scenario A: High-dimensional multimodal candidate pool (N=3000-5000, d=24-32).

    Standardized (unit-variance) multimodal landscape in R^d with one global optimum cluster
    and multiple competitive local traps, plus realistic noisy observations (sigma=0.25).
    """
    rng = np.random.default_rng(seed)

    raw_centers = rng.normal(0.0, 1.0, size=(n_modes, dim))
    centers = raw_centers / np.linalg.norm(raw_centers, axis=1, keepdims=True) * 1.8

    amplitudes = rng.uniform(1.0, 2.3, size=n_modes)
    amplitudes[0] = 3.8  # global mode
    amplitudes[1] = 2.6  # competitive local trap
    amplitudes[2] = 2.4  # competitive local trap
    mode_scales = rng.uniform(0.95, 1.35, size=n_modes)
    mode_scales[0] = 1.05

    n_clustered = int(0.65 * n_candidates)
    n_bg = n_candidates - n_clustered
    assigned_modes = rng.integers(0, n_modes, size=n_clustered)
    X_clustered = centers[assigned_modes] + rng.normal(0.0, 0.35, size=(n_clustered, dim))
    X_bg = rng.normal(0.0, 0.65, size=(n_bg, dim))
    X_cand = np.vstack([X_clustered, X_bg])
    X_cand = X_cand[rng.permutation(n_candidates)]

    mode_vals = np.empty((n_candidates, n_modes), dtype=np.float64)
    for m in range(n_modes):
        diff = X_cand - centers[m][None, :]
        dist_sq = np.sum(diff * diff, axis=1)
        mode_vals[:, m] = amplitudes[m] * np.exp(-0.5 * dist_sq / (mode_scales[m] ** 2))

    f_raw = np.max(mode_vals, axis=1) + 0.15 * np.sum(mode_vals, axis=1)
    w_wave = rng.normal(0.0, 0.25, size=dim)
    f_raw += 0.20 * np.sin(X_cand @ w_wave)

    f_true = (f_raw - float(np.mean(f_raw))) / max(float(np.std(f_raw)), 1e-8)
    f_star = float(np.max(f_true))
    best_idx = int(np.argmax(f_true))

    return {
        "name": "high_d_multimodal",
        "X_cand": X_cand,
        "f_true": f_true,
        "f_star": f_star,
        "best_idx": best_idx,
        "noise_std": float(noise_std),
        "dim": int(dim),
        "n_candidates": int(n_candidates),
        "centers": centers,
    }


def make_misspecified_nonstationary_problem(
    n_candidates: int = 3200,
    dim: int = 16,
    noise_std: float = 0.22,
    seed: int = 30,
) -> Dict[str, Any]:
    """Scenario B: Deliberately misspecified non-stationary objective with domain prior.

    A broad smooth deceptive hill aligned with a smooth domain prior pi(x) dominates the
    warm-start region, while a rare sharp localized global peak and a piecewise half-space
    high-frequency warp lie in an opposite regime where low-degree smooth surrogates incur
    substantial misspecification error eps_t > sigma.
    """
    rng = np.random.default_rng(seed)

    u_dir = rng.normal(0.0, 1.0, size=dim)
    u_dir /= np.linalg.norm(u_dir)
    v_orth = rng.normal(0.0, 1.0, size=dim)
    v_orth -= np.dot(v_orth, u_dir) * u_dir
    v_orth /= np.linalg.norm(v_orth)

    c_trap = 1.15 * u_dir
    c_global = -1.45 * u_dir + 0.85 * v_orth

    # Pool: 3% rare sharp global peak, 35% deceptive smooth hill, 62% background
    n_glob = int(0.03 * n_candidates)
    n_trap = int(0.35 * n_candidates)
    n_bg = n_candidates - n_glob - n_trap

    X_bg = rng.normal(0.0, 0.72, size=(n_bg, dim))
    X_trap = c_trap[None, :] + rng.normal(0.0, 0.40, size=(n_trap, dim))
    X_glob = c_global[None, :] + rng.normal(0.0, 0.22, size=(n_glob, dim))

    X_cand = np.vstack([X_bg, X_trap, X_glob])
    X_cand = X_cand[rng.permutation(n_candidates)]

    # Smooth domain prior pi(x) aligned with the deceptive broad hill
    def prior_fn(X: np.ndarray) -> np.ndarray:
        return 0.75 * (X @ u_dir) + np.exp(-0.25 * np.sum((X - c_trap[None, :]) ** 2, axis=1))

    d_trap_sq = np.sum((X_cand - c_trap[None, :]) ** 2, axis=1)
    d_glob_sq = np.sum((X_cand - c_global[None, :]) ** 2, axis=1)
    w_hf = rng.normal(0.0, 1.0, size=dim)
    w_hf /= np.linalg.norm(w_hf)

    # Non-stationary objective: broad hill + linear drift + half-space cosine + sharp peak
    half_mask = (X_cand @ v_orth > 0.0).astype(np.float64)
    f_raw = (
        1.90 * np.exp(-0.22 * d_trap_sq)
        + 0.40 * (X_cand @ u_dir)
        + 0.85 * half_mask * np.cos(4.5 * (X_cand @ w_hf))
        + 6.50 * np.exp(-0.65 * d_glob_sq)
    )

    f_true = (f_raw - float(np.mean(f_raw))) / max(float(np.std(f_raw)), 1e-8)
    f_star = float(np.max(f_true))
    best_idx = int(np.argmax(f_true))

    return {
        "name": "misspecified_nonstationary",
        "X_cand": X_cand,
        "f_true": f_true,
        "f_star": f_star,
        "best_idx": best_idx,
        "noise_std": float(noise_std),
        "dim": int(dim),
        "n_candidates": int(n_candidates),
        "prior_fn": prior_fn,
        "c_global": c_global,
        "c_trap": c_trap,
    }


def evaluate_optimizer(
    optimizer: BaseBatchOptimizer,
    X_cand: np.ndarray,
    f_true: np.ndarray,
    f_star: float,
    init_indices: np.ndarray,
    noise_std: float,
    batch_size: int,
    n_rounds: int,
    eval_seed: int = 0,
) -> Dict[str, Any]:
    """Run closed-loop parallel BO for n_rounds and collect regret, diversity, and timing."""
    rng = np.random.default_rng(eval_seed)
    n_cand = X_cand.shape[0]
    observed_mask = np.zeros(n_cand, dtype=bool)
    observed_mask[init_indices] = True

    obs_indices = [int(i) for i in init_indices]
    y_obs_list = [float(v) for v in (f_true[init_indices] + rng.normal(0.0, noise_std, size=init_indices.size))]

    regret_curve: List[float] = [float(f_star - np.max(f_true[obs_indices]))]
    batch_diversities: List[float] = []
    hyp_mean_cosines: List[float] = []
    hyp_mean_angles: List[float] = []

    t_start = time.perf_counter()
    for _ in range(n_rounds):
        X_obs = X_cand[obs_indices]
        y_obs = np.asarray(y_obs_list, dtype=np.float64)

        optimizer.fit(X_obs, y_obs)
        batch_idx = optimizer.select_batch(X_cand, batch_size=batch_size, observed_mask=observed_mask)

        if batch_idx.size == 0:
            break

        batch_diversities.append(batch_pairwise_distance(X_cand[batch_idx]))
        if isinstance(optimizer, VanillaBOL) and optimizer.last_Z is not None:
            cos_stats = pairwise_cosine_stats(optimizer.last_Z)
            hyp_mean_cosines.append(cos_stats["mean_cosine"])
            hyp_mean_angles.append(cos_stats["mean_angle_deg"])

        observed_mask[batch_idx] = True
        obs_indices.extend(int(i) for i in batch_idx)
        y_new = f_true[batch_idx] + rng.normal(0.0, noise_std, size=batch_idx.size)
        y_obs_list.extend(float(v) for v in y_new)

        best_so_far = float(np.max(f_true[obs_indices]))
        regret_curve.append(float(f_star - best_so_far))

    elapsed_s = float(time.perf_counter() - t_start)

    result: Dict[str, Any] = {
        "method": optimizer.name,
        "final_regret": float(regret_curve[-1]),
        "best_value": float(f_star - regret_curve[-1]),
        "f_star": float(f_star),
        "regret_curve": regret_curve,
        "mean_batch_diversity": float(np.mean(batch_diversities)) if batch_diversities else 0.0,
        "wall_time_s": elapsed_s,
        "n_evals": int(len(obs_indices)),
    }

    if hyp_mean_cosines:
        result["mean_hyp_cosine"] = float(np.mean(hyp_mean_cosines))
        result["mean_hyp_angle_deg"] = float(np.mean(hyp_mean_angles))

    if isinstance(optimizer, VanillaBOL) and optimizer.c_history:
        result["mean_c_t"] = float(np.mean(optimizer.c_history))
        result["final_c_t"] = float(optimizer.c_history[-1])
        result["c_history"] = [float(v) for v in optimizer.c_history]

    if isinstance(optimizer, (BOLAdapt, BOLDiv)) and optimizer.eps_hat_history:
        result["mean_eps_hat"] = float(np.mean(optimizer.eps_hat_history))
        result["final_eps_hat"] = float(optimizer.eps_hat_history[-1])

    return result


def run_scenario_a(
    n_candidates: int = 4000,
    dim: int = 24,
    batch_size: int = 16,
    n_init: int = 16,
    n_rounds: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run Scenario A: High-D multimodal candidate pool benchmark (N=4000, d=24, q=16)."""
    prob = make_high_d_multimodal_problem(
        n_candidates=n_candidates,
        dim=dim,
        noise_std=0.25,
        seed=seed,
    )
    X_cand = prob["X_cand"]
    f_true = prob["f_true"]
    f_star = prob["f_star"]
    noise_std = prob["noise_std"]
    global_center = prob["centers"][0]

    init_rng = np.random.default_rng(seed + 1000)
    dist_to_global = np.linalg.norm(X_cand - global_center[None, :], axis=1)
    eligible = np.flatnonzero(dist_to_global > 1.8)
    init_indices = init_rng.choice(eligible, size=n_init, replace=False)

    def make_fmap() -> FeatureMap:
        return RandomFourierFeatureMap(
            input_dim=dim,
            num_features=256,
            lengthscale=1.6,
            kernel="rbf",
            include_bias=True,
            seed=seed + 7,
        )

    optimizers: List[BaseBatchOptimizer] = [
        RandomSearchOptimizer(seed=seed + 1, name="Random Search"),
        KrigingBelieverGPBO(
            lengthscale=1.6,
            signal_var=1.0,
            noise_std=noise_std,
            beta=2.0,
            name="GP-BO (Kriging Believer)",
        ),
        VanillaBOL(
            feature_map=make_fmap(),
            noise_std=noise_std,
            prior_var=1.0,
            inflation_c=0.5,
            seed=seed + 2,
            name="Vanilla BOL (c=0.5)",
        ),
        BOLAdapt(
            feature_map=make_fmap(),
            noise_std=noise_std,
            prior_var=1.0,
            c_fallback=0.5,
            seed=seed + 3,
            name="BOL-Adapt",
        ),
        BOLDiv(
            feature_map=make_fmap(),
            noise_std=noise_std,
            prior_var=1.0,
            inflation_c=0.5,
            seed=seed + 4,
            name="BOL-Div",
        ),
        BOLAdaptDiv(
            feature_map=make_fmap(),
            noise_std=noise_std,
            prior_var=1.0,
            c_fallback=0.5,
            seed=seed + 5,
            name="BOL-AdaptDiv",
        ),
    ]

    methods_out: Dict[str, Dict[str, Any]] = {}
    for idx, opt in enumerate(optimizers):
        res = evaluate_optimizer(
            optimizer=opt,
            X_cand=X_cand,
            f_true=f_true,
            f_star=f_star,
            init_indices=init_indices,
            noise_std=noise_std,
            batch_size=batch_size,
            n_rounds=n_rounds,
            eval_seed=seed + 500 + idx,
        )
        methods_out[opt.name] = res

    gp_time = max(methods_out["GP-BO (Kriging Believer)"]["wall_time_s"], 1e-9)
    for m in methods_out.values():
        m["speedup_vs_gp"] = float(gp_time / max(m["wall_time_s"], 1e-9))

    return {
        "scenario": "Scenario A: High-D Multimodal Candidate Pool",
        "config": {
            "N": int(n_candidates),
            "d": int(dim),
            "q": int(batch_size),
            "n_init": int(n_init),
            "n_rounds": int(n_rounds),
            "noise_std": float(noise_std),
            "f_star": float(f_star),
            "feature_map": "RFF (D=256 + bias, RBF)",
        },
        "methods": methods_out,
    }


def run_scenario_b(
    n_candidates: int = 3200,
    dim: int = 16,
    batch_size: int = 16,
    n_init: int = 16,
    n_rounds: int = 10,
    seed: int = 30,
) -> Dict[str, Any]:
    """Run Scenario B: Deliberately misspecified non-stationary objective."""
    prob = make_misspecified_nonstationary_problem(
        n_candidates=n_candidates,
        dim=dim,
        noise_std=0.22,
        seed=seed,
    )
    X_cand = prob["X_cand"]
    f_true = prob["f_true"]
    f_star = prob["f_star"]
    noise_std = prob["noise_std"]
    prior_fn: Callable[[np.ndarray], np.ndarray] = prob["prior_fn"]
    c_trap = prob["c_trap"]

    # Warm-start from the broad deceptive hill so surrogate misspecification is decisive
    init_rng = np.random.default_rng(seed + 2000)
    dist_to_trap = np.linalg.norm(X_cand - c_trap[None, :], axis=1)
    eligible = np.flatnonzero(dist_to_trap < 2.0)
    init_indices = init_rng.choice(eligible, size=n_init, replace=False)

    # Smooth low-degree stereographic polynomial (Eqs. 5-6) + Learnable Domain Prior (Eq. 8)
    def make_fmap() -> FeatureMap:
        return CompositeFeatureMap(
            maps=[
                StereographicPolyFeatureMap(input_dim=dim, degree=2, scale=2.0, degree_decay=0.35),
                DomainPriorFeatureMap(prior_fn=prior_fn, prior_dim=1, prior_weight_var=1.5, bias_var=1.5),
            ]
        )

    optimizers: List[BaseBatchOptimizer] = [
        RandomSearchOptimizer(seed=seed + 1, name="Random Search"),
        KrigingBelieverGPBO(
            lengthscale=2.0,
            signal_var=1.0,
            noise_std=noise_std,
            beta=2.0,
            name="GP-BO (Kriging Believer)",
        ),
        VanillaBOL(
            feature_map=make_fmap(),
            noise_std=noise_std,
            prior_var=0.4,
            inflation_c=0.1,
            seed=seed + 2,
            name="Vanilla BOL (c=0.1)",
        ),
        BOLAdapt(
            feature_map=make_fmap(),
            noise_std=noise_std,
            prior_var=0.4,
            c_fallback=0.1,
            seed=seed + 3,
            name="BOL-Adapt",
        ),
        BOLDiv(
            feature_map=make_fmap(),
            noise_std=noise_std,
            prior_var=0.4,
            inflation_c=0.5,
            seed=seed + 4,
            name="BOL-Div",
        ),
        BOLAdaptDiv(
            feature_map=make_fmap(),
            noise_std=noise_std,
            prior_var=0.4,
            c_fallback=0.1,
            seed=seed + 5,
            name="BOL-AdaptDiv",
        ),
    ]

    methods_out: Dict[str, Dict[str, Any]] = {}
    for idx, opt in enumerate(optimizers):
        res = evaluate_optimizer(
            optimizer=opt,
            X_cand=X_cand,
            f_true=f_true,
            f_star=f_star,
            init_indices=init_indices,
            noise_std=noise_std,
            batch_size=batch_size,
            n_rounds=n_rounds,
            eval_seed=seed + 600 + idx,
        )
        methods_out[opt.name] = res

    gp_time = max(methods_out["GP-BO (Kriging Believer)"]["wall_time_s"], 1e-9)
    for m in methods_out.values():
        m["speedup_vs_gp"] = float(gp_time / max(m["wall_time_s"], 1e-9))

    return {
        "scenario": "Scenario B: Misspecified Non-Stationary Objective",
        "config": {
            "N": int(n_candidates),
            "d": int(dim),
            "q": int(batch_size),
            "n_init": int(n_init),
            "n_rounds": int(n_rounds),
            "noise_std": float(noise_std),
            "f_star": float(f_star),
            "feature_map": "Stereographic Poly Psi_2 (Eq. 5-6) + Domain Prior (Eq. 8)",
        },
        "methods": methods_out,
    }


def run_all_benchmarks() -> Dict[str, Any]:
    """Run both Scenario A and Scenario B and return a unified JSON-serializable report."""
    # Lightweight BLAS warmup so first-method timing isn't skewed by lazy library init
    _w = np.eye(32, dtype=np.float64)
    _ = np.linalg.cholesky(_w @ _w.T)

    t0 = time.perf_counter()
    scen_a = run_scenario_a()
    scen_b = run_scenario_b()
    total_time = float(time.perf_counter() - t0)

    return {
        "paper": "arXiv:2612.18909",
        "title": "Traveling Light: A Bayesian Optimization Layer for Parallel Experimental Design (BOL)",
        "total_wall_time_s": total_time,
        "scenario_a": scen_a,
        "scenario_b": scen_b,
    }
