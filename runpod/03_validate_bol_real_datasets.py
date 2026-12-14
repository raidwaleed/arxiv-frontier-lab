#!/usr/bin/env python3
from __future__ import annotations

"""
RunPod Validation Script 03: Real Public Scientific/Tabular Dataset Benchmarks
for BOL-Adapt, BOL-Div, and BOL-AdaptDiv (`06_bol_optimizer/bol_opt`).

Benchmarks 6 parallel batch black-box optimizers across 10 seeds:
  1. Vanilla BOL          (fixed c=0.5, i.i.d. Gaussian hypotheses)
  2. BOL-Adapt            (LOO misspecification-driven adaptive c_t)
  3. BOL-Div              (antipodal-orthogonal spherical hypothesis packing)
  4. BOL-AdaptDiv (Ours)  (adaptive c_t + orthogonal-antipodal packing)
  5. GP-BO                (Kriging Believer Gaussian Process BO)
  6. Random Search        (uniform baseline)

Public real-world scientific datasets (auto-downloaded via HTTPS CSV on RunPod;
clean deterministic offline surrogate fallback in `--dry-run` or offline mode):
  1. MoleculeNet ESOL (Delaney)   — 1,128 real organic molecules (chemistry, 18 features)
  2. UCI Concrete Strength        — 1,030 real concrete formulations (materials, 8 features)
  3. NASA Airfoil Self-Noise      — 1,503 real wind-tunnel assays (aerospace, 5 features)

Zero top-level `torch`/`transformers`/`scikit-learn` imports; Python 3.9.6 compatible.
Saves `bol_real_results.json`.
"""

import argparse
import csv
import io
import json
import math
import os
import ssl
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_RUNPOD_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _RUNPOD_DIR.parent
_LAB06_DIR = _REPO_ROOT / "06_bol_optimizer"
if str(_LAB06_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB06_DIR))

from bol_opt import (  # noqa: E402
    BOLAdapt,
    BOLAdaptDiv,
    BOLDiv,
    KrigingBelieverGPBO,
    RandomFourierFeatureMap,
    RandomSearchOptimizer,
    VanillaBOL,
    evaluate_optimizer,
)


DATASET_URLS: Dict[str, Tuple[str, ...]] = {
    "esol": (
        "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
        "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv",
    ),
    "concrete": (
        "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/concrete.csv",
        "https://raw.githubusercontent.com/selva86/datasets/master/Concrete_Data.csv",
    ),
    "airfoil": (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00291/airfoil_self_noise.dat",
        "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airfoil_self_noise.csv",
    ),
}


def _make_ssl_context() -> ssl.SSLContext:
    """Create SSL context using macOS /etc/ssl/cert.pem when present (Xcode Python 3.9 fix)."""
    ca_path = Path("/etc/ssl/cert.pem")
    if ca_path.is_file():
        return ssl.create_default_context(cafile=str(ca_path))
    return ssl.create_default_context()


def _fetch_text_with_cache(
    name: str,
    urls: Sequence[str],
    cache_dir: Path,
    timeout_s: float = 15.0,
) -> Tuple[Optional[str], str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{name}.dat"
    if cache_file.exists() and cache_file.stat().st_size > 100:
        return cache_file.read_text(encoding="utf-8", errors="ignore"), f"cached:{cache_file}"

    ssl_ctx = _make_ssl_context()
    for url in urls:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "arxiv-frontier-lab/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s, context=ssl_ctx) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
            if len(raw.strip().splitlines()) >= 100:
                cache_file.write_text(raw, encoding="utf-8")
                return raw, url
        except Exception:
            continue
    return None, "download_failed"


def _featurize_smiles_stdlib(smiles: str) -> List[float]:
    """RDKit-free pure-Python molecular descriptor vector from a SMILES string (13 dims)."""
    s = smiles.strip()
    n_len = max(len(s), 1)
    n_cl = s.count("Cl")
    n_br = s.count("Br")
    # Remove two-letter halogens before counting single-letter atoms
    s_clean = s.replace("Cl", "").replace("Br", "")
    n_c = s_clean.count("C") + s_clean.count("c")
    n_n = s_clean.count("N") + s_clean.count("n")
    n_o = s_clean.count("O") + s_clean.count("o")
    n_s = s_clean.count("S") + s_clean.count("s")
    n_f = s_clean.count("F")
    n_p = s_clean.count("P") + s_clean.count("p")
    n_arom = sum(1 for ch in s_clean if ch in "cnosp")
    n_double = s.count("=")
    n_triple = s.count("#")
    n_branch = s.count("(")
    n_digits = sum(1 for ch in s if ch.isdigit())
    return [
        float(n_len),
        float(n_c),
        float(n_n),
        float(n_o),
        float(n_s),
        float(n_f),
        float(n_p),
        float(n_cl),
        float(n_br),
        float(n_arom) / float(n_len),
        float(n_double),
        float(n_triple),
        float(n_branch + 0.5 * n_digits),
    ]


def _parse_esol_csv(raw_text: str) -> Tuple[np.ndarray, np.ndarray]:
    reader = csv.DictReader(io.StringIO(raw_text))
    xs: List[List[float]] = []
    ys: List[float] = []
    # Exclude "ESOL predicted log solubility in mols per litre" to prevent target leakage!
    num_cols = (
        "Molecular Weight",
        "Number of H-Bond Donors",
        "Number of Rings",
        "Number of Rotatable Bonds",
        "Polar Surface Area",
    )
    for row in reader:
        try:
            y_val = float(row["measured log solubility in mols per litre"])
            tab = [float(row[c]) for c in num_cols]
            smi_feats = _featurize_smiles_stdlib(row["smiles"])
            xs.append(tab + smi_feats)
            ys.append(y_val)
        except Exception:
            continue
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def _parse_numeric_table(raw_text: str, invert_target: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    rows: List[List[float]] = []
    for ln in lines:
        sep = "," if "," in ln else (";" if ";" in ln else None)
        parts = ln.split(sep) if sep is not None else ln.split()
        try:
            vals = [float(p.strip()) for p in parts]
            if len(vals) >= 3:
                rows.append(vals)
        except ValueError:
            continue  # Skip header row
    arr = np.asarray(rows, dtype=np.float64)
    X = arr[:, :-1]
    y = -arr[:, -1] if invert_target else arr[:, -1]
    return X, y


def _make_offline_scientific_dataset(name: str, seed: int = 101) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic offline scientific surrogate matching each dataset's geometry."""
    rng = np.random.default_rng(seed + (abs(hash(name)) % 1000))
    if name == "esol":
        n, d = 600, 18
        X = rng.normal(0.0, 1.0, size=(n, d))
        # Non-stationary logS-like response: linear polarity + hydrophobic cluster peaks + sharp solubility sweet spot
        w = rng.normal(0.0, 0.5, size=d)
        c1 = np.zeros(d); c1[:6] = 1.4
        c2 = np.zeros(d); c2[6:12] = -1.6
        y = (
            X @ w
            + 2.4 * np.exp(-0.18 * np.sum((X - c1) ** 2, axis=1))
            + 4.2 * np.exp(-0.45 * np.sum((X - c2) ** 2, axis=1))
            + 0.4 * np.sin(2.5 * X[:, 0] * X[:, 1])
        )
    elif name == "concrete":
        n, d = 600, 8
        X = rng.uniform(-1.5, 1.5, size=(n, d))
        # Nonlinear water-cement ratio interaction + curing age saturation + sharp high-strength mix
        c_opt = np.array([1.1, 0.4, -0.5, -1.2, 0.9, -0.2, -0.3, 1.1])
        y = (
            35.0
            + 12.0 * X[:, 0]
            - 9.0 * X[:, 3]
            + 6.5 * np.tanh(X[:, 7])
            + 28.0 * np.exp(-0.55 * np.sum((X - c_opt) ** 2, axis=1))
            + 5.0 * np.cos(2.0 * X[:, 0] - X[:, 3])
        )
    else:  # airfoil
        n, d = 600, 5
        X = rng.uniform(-1.5, 1.5, size=(n, d))
        c_quiet = np.array([-0.8, -0.9, 1.0, -0.6, -1.1])
        y = (
            -125.0
            - 4.5 * X[:, 0]
            - 3.2 * (X[:, 1] ** 2)
            + 14.0 * np.exp(-0.75 * np.sum((X - c_quiet) ** 2, axis=1))
            + 2.2 * np.sin(3.0 * X[:, 2] + X[:, 4])
        )
    return X, y


def load_scientific_dataset(
    name: str,
    cache_dir: Path,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Load real public CSV dataset (or offline surrogate in dry-run / offline mode)."""
    data_source = "offline_fallback"
    X_raw: Optional[np.ndarray] = None
    y_raw: Optional[np.ndarray] = None

    if not dry_run and name in DATASET_URLS:
        raw_text, src = _fetch_text_with_cache(name, DATASET_URLS[name], cache_dir)
        if raw_text is not None:
            try:
                if name == "esol":
                    X_raw, y_raw = _parse_esol_csv(raw_text)
                elif name == "concrete":
                    X_raw, y_raw = _parse_numeric_table(raw_text, invert_target=False)
                elif name == "airfoil":
                    X_raw, y_raw = _parse_numeric_table(raw_text, invert_target=True)
                if X_raw is not None and X_raw.shape[0] >= 100:
                    data_source = f"real_public_csv ({src})"
                else:
                    X_raw, y_raw = None, None
            except Exception:
                X_raw, y_raw = None, None

    if X_raw is None or y_raw is None:
        X_raw, y_raw = _make_offline_scientific_dataset(name)
        data_source = "offline_dry_run_surrogate" if dry_run else "offline_fallback_surrogate"

    # Standardize features & target for scale-invariant kernel comparison
    x_mean = X_raw.mean(axis=0)
    x_std = np.where(X_raw.std(axis=0) > 1e-8, X_raw.std(axis=0), 1.0)
    X_std = (X_raw - x_mean) / x_std

    y_mean = float(y_raw.mean())
    y_std = max(float(y_raw.std()), 1e-8)
    y_norm = (y_raw - y_mean) / y_std

    return {
        "name": name,
        "data_source": data_source,
        "n_candidates": int(X_std.shape[0]),
        "dim": int(X_std.shape[1]),
        "X_cand": X_std,
        "f_true": y_norm,
        "f_star": float(np.max(y_norm)),
        "y_raw_mean": y_mean,
        "y_raw_std": y_std,
        "y_raw_max": float(np.max(y_raw)),
    }


def benchmark_dataset(
    ds: Dict[str, Any],
    n_seeds: int = 10,
    n_init: int = 12,
    batch_size: int = 8,
    n_rounds: int = 10,
    num_features: int = 192,
    obs_noise_std: float = 0.22,
    c_max: float = 12.0,
    base_seed: int = 0,
) -> Dict[str, Any]:
    """Run all 6 optimizers across `n_seeds` on a standardized dataset."""
    X_cand = ds["X_cand"]
    f_true = ds["f_true"]
    f_star = ds["f_star"]
    dim = ds["dim"]
    n_cand = ds["n_candidates"]
    lengthscale = max(1.0, math.sqrt(float(dim)) * 0.75)

    method_names = (
        "Vanilla BOL",
        "BOL-Adapt",
        "BOL-Div",
        "BOL-AdaptDiv",
        "BOL-AdaptDiv (c_max=2.0)",
        "GP-BO (Kriging Believer)",
        "Random Search",
    )
    per_method_runs: Dict[str, List[Dict[str, Any]]] = {m: [] for m in method_names}

    for s_idx in range(n_seeds):
        seed = base_seed + s_idx * 17 + 3
        rng = np.random.default_rng(seed)
        init_idx = rng.choice(n_cand, size=min(n_init, n_cand // 4), replace=False)

        def _make_fmap(fmap_seed: int) -> RandomFourierFeatureMap:
            return RandomFourierFeatureMap(
                input_dim=dim,
                num_features=num_features,
                lengthscale=lengthscale,
                kernel="rbf",
                include_bias=True,
                seed=fmap_seed,
            )

        optimizers = [
            VanillaBOL(
                feature_map=_make_fmap(seed + 101),
                noise_std=obs_noise_std,
                prior_var=1.0,
                inflation_c=0.5,
                seed=seed + 201,
            ),
            BOLAdapt(
                feature_map=_make_fmap(seed + 101),
                noise_std=obs_noise_std,
                prior_var=1.0,
                c_fallback=0.5,
                c_max=c_max,
                seed=seed + 201,
            ),
            BOLDiv(
                feature_map=_make_fmap(seed + 101),
                noise_std=obs_noise_std,
                prior_var=1.0,
                inflation_c=0.5,
                seed=seed + 201,
            ),
            BOLAdaptDiv(
                feature_map=_make_fmap(seed + 101),
                noise_std=obs_noise_std,
                prior_var=1.0,
                c_fallback=0.5,
                c_max=c_max,
                seed=seed + 201,
            ),
            BOLAdaptDiv(
                feature_map=_make_fmap(seed + 101),
                noise_std=obs_noise_std,
                prior_var=1.0,
                c_fallback=0.5,
                c_max=2.0,
                seed=seed + 201,
                name="BOL-AdaptDiv (c_max=2.0)",
            ),
            KrigingBelieverGPBO(
                lengthscale=lengthscale,
                signal_var=1.0,
                noise_std=obs_noise_std,
                beta=2.0,
            ),
            RandomSearchOptimizer(seed=seed + 201),
        ]

        for m_name, opt in zip(method_names, optimizers):
            res = evaluate_optimizer(
                optimizer=opt,
                X_cand=X_cand,
                f_true=f_true,
                f_star=f_star,
                init_indices=init_idx,
                noise_std=obs_noise_std,
                batch_size=batch_size,
                n_rounds=n_rounds,
                eval_seed=seed + 500,
            )
            per_method_runs[m_name].append(res)

    summary_methods: Dict[str, Any] = {}
    for m_name in method_names:
        runs = per_method_runs[m_name]
        regrets = [r["final_regret"] for r in runs]
        divs = [r["mean_batch_diversity"] for r in runs]
        times = [r["wall_time_s"] for r in runs]
        best_vals = [r["best_value"] for r in runs]
        best_raws = [ds["y_raw_mean"] + ds["y_raw_std"] * bv for bv in best_vals]

        entry: Dict[str, Any] = {
            "final_regret_mean": round(float(np.mean(regrets)), 4),
            "final_regret_std": round(float(np.std(regrets)), 4),
            "best_raw_mean": round(float(np.mean(best_raws)), 4),
            "raw_optimum": round(float(ds["y_raw_max"]), 4),
            "mean_batch_diversity": round(float(np.mean(divs)), 4),
            "mean_wall_time_s": round(float(np.mean(times)), 4),
        }
        if "mean_c_t" in runs[0]:
            entry["mean_c_t"] = round(float(np.mean([r["mean_c_t"] for r in runs])), 4)
        if "mean_eps_hat" in runs[0]:
            entry["mean_eps_hat"] = round(float(np.mean([r["mean_eps_hat"] for r in runs])), 4)
        if "mean_hyp_angle_deg" in runs[0]:
            entry["mean_hyp_angle_deg"] = round(
                float(np.mean([r["mean_hyp_angle_deg"] for r in runs])), 2
            )
        summary_methods[m_name] = entry

    # Compute BOL-AdaptDiv speedup vs GP-BO and regret comparison vs Vanilla BOL
    gp_t = max(summary_methods["GP-BO (Kriging Believer)"]["mean_wall_time_s"], 1e-6)
    ad_t = max(summary_methods["BOL-AdaptDiv"]["mean_wall_time_s"], 1e-6)
    van_reg = summary_methods["Vanilla BOL"]["final_regret_mean"]
    ad_reg = summary_methods["BOL-AdaptDiv"]["final_regret_mean"]
    ad2_reg = summary_methods["BOL-AdaptDiv (c_max=2.0)"]["final_regret_mean"]
    win_vs_van = float(
        np.mean(
            [
                r_ad["final_regret"] <= r_v["final_regret"]
                for r_ad, r_v in zip(
                    per_method_runs["BOL-AdaptDiv"], per_method_runs["Vanilla BOL"]
                )
            ]
        )
    )
    win_c2_vs_van = float(
        np.mean(
            [
                r_ad2["final_regret"] <= r_v["final_regret"]
                for r_ad2, r_v in zip(
                    per_method_runs["BOL-AdaptDiv (c_max=2.0)"],
                    per_method_runs["Vanilla BOL"],
                )
            ]
        )
    )
    win_vs_rand = float(
        np.mean(
            [
                r_ad["final_regret"] < r_r["final_regret"]
                for r_ad, r_r in zip(
                    per_method_runs["BOL-AdaptDiv"], per_method_runs["Random Search"]
                )
            ]
        )
    )

    return {
        "dataset": ds["name"],
        "data_source": ds["data_source"],
        "n_candidates": ds["n_candidates"],
        "dim": ds["dim"],
        "n_seeds": n_seeds,
        "n_init": n_init,
        "batch_size": batch_size,
        "n_rounds": n_rounds,
        "methods": summary_methods,
        "comparisons": {
            "bol_adaptdiv_speedup_vs_gpbo": round(gp_t / ad_t, 2),
            "bol_adaptdiv_vs_vanilla_regret_delta": round(ad_reg - van_reg, 4),
            "bol_adaptdiv_cmax2_vs_vanilla_regret_delta": round(ad2_reg - van_reg, 4),
            "bol_adaptdiv_win_or_tie_rate_vs_vanilla": round(win_vs_van, 3),
            "bol_adaptdiv_cmax2_win_or_tie_rate_vs_vanilla": round(win_c2_vs_van, 3),
            "bol_adaptdiv_win_rate_vs_random": round(win_vs_rand, 3),
        },
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Benchmark BOL-Adapt/Div/AdaptDiv vs GP-BO & Random Search on real scientific datasets."
    )
    ap.add_argument(
        "--datasets",
        default="esol,concrete,airfoil",
        help="Comma-separated dataset names from {esol, concrete, airfoil}.",
    )
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--n-init", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-rounds", type=int, default=10)
    ap.add_argument("--num-features", type=int, default=192)
    ap.add_argument("--cache-dir", default="/tmp/bol_real_datasets_cache")
    ap.add_argument("--output", default="bol_real_results.json")
    ap.add_argument("--dry-run", action="store_true", help="Fast offline verification (2 seeds, 4 rounds).")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.perf_counter()
    ds_names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    n_seeds = min(args.n_seeds, 2) if args.dry_run else args.n_seeds
    n_rounds = min(args.n_rounds, 4) if args.dry_run else args.n_rounds
    num_features = min(args.num_features, 96) if args.dry_run else args.num_features

    cache_dir = Path(args.cache_dir)
    results_by_ds: Dict[str, Any] = {}
    for name in ds_names:
        ds = load_scientific_dataset(name, cache_dir=cache_dir, dry_run=args.dry_run)
        print(
            f"[bol-real] Benchmarking {name} ({ds['data_source']}, "
            f"N={ds['n_candidates']}, d={ds['dim']}, seeds={n_seeds}, rounds={n_rounds})...",
            flush=True,
        )
        res = benchmark_dataset(
            ds,
            n_seeds=n_seeds,
            n_init=args.n_init,
            batch_size=args.batch_size,
            n_rounds=n_rounds,
            num_features=num_features,
        )
        results_by_ds[name] = res
        m = res["methods"]
        print(
            f"[bol-real] {name}: Vanilla={m['Vanilla BOL']['final_regret_mean']:.4f} | "
            f"AdaptDiv={m['BOL-AdaptDiv']['final_regret_mean']:.4f} "
            f"(c_t={m['BOL-AdaptDiv'].get('mean_c_t', 0):.2f}) | "
            f"AdaptDiv(c<=2)={m['BOL-AdaptDiv (c_max=2.0)']['final_regret_mean']:.4f} "
            f"(c_t={m['BOL-AdaptDiv (c_max=2.0)'].get('mean_c_t', 0):.2f}) | "
            f"GP-BO={m['GP-BO (Kriging Believer)']['final_regret_mean']:.4f} "
            f"({res['comparisons']['bol_adaptdiv_speedup_vs_gpbo']:.1f}x faster) | "
            f"Rand={m['Random Search']['final_regret_mean']:.4f}",
            flush=True,
        )

    payload = {
        "mode": "dry_run" if args.dry_run else "real_datasets",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_seeds": n_seeds,
        "n_rounds": n_rounds,
        "batch_size": args.batch_size,
        "datasets": results_by_ds,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[bol-real] Wrote results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
