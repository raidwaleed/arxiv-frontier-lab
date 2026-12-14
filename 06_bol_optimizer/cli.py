from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure sibling modules resolve cleanly when invoked directly via `python3 cli.py`
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from api import BOLOptimizer, BatchRecommendation


def _is_float(val: Any) -> bool:
    try:
        float(val)
        return True
    except (TypeError, ValueError):
        return False


def _detect_format(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        return "json"
    if ext == ".csv":
        return "csv"
    raise ValueError(f"Unsupported file extension '{ext}' for '{path}'. Use .csv or .json.")


def load_candidates(
    path: str,
    feature_cols: Optional[Sequence[str]] = None,
    id_col: str = "id",
) -> Tuple[np.ndarray, List[Any], List[str]]:
    """Load candidate pool from CSV or JSON.

    Returns ``(X, ids, feature_names)``.
    Supported JSON shapes:
    - ``{"X": [[...], ...], "ids": [...], "feature_names": [...]}`` (ids/feature_names optional)
    - ``[{"id": ..., "x0": ..., "x1": ...}, ...]``
    - ``[[...], ...]``
    """
    fmt = _detect_format(path)
    if fmt == "json":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            if "X" not in data:
                raise ValueError("JSON object candidate file must contain key 'X'.")
            X = np.asarray(data["X"], dtype=np.float64)
            if X.ndim != 2:
                raise ValueError(f"Candidate matrix 'X' must be 2D, got shape {X.shape}.")
            ids = list(data.get("ids", list(range(X.shape[0]))))
            fnames = list(data.get("feature_names", [f"x{j}" for j in range(X.shape[1])]))
            return X, ids, fnames
        if isinstance(data, list):
            if len(data) == 0:
                raise ValueError("Candidate JSON list is empty.")
            if isinstance(data[0], dict):
                keys = list(data[0].keys())
                if feature_cols is not None:
                    fnames = list(feature_cols)
                else:
                    fnames = [k for k in keys if k != id_col and _is_float(data[0][k])]
                if not fnames:
                    raise ValueError("Could not infer numeric feature columns from candidate JSON records.")
                X = np.array([[float(row[k]) for k in fnames] for row in data], dtype=np.float64)
                ids = [row[id_col] if id_col in row else i for i, row in enumerate(data)]
                return X, ids, fnames
            X = np.asarray(data, dtype=np.float64)
            if X.ndim != 2:
                raise ValueError(f"Candidate JSON array must be 2D, got shape {X.shape}.")
            return X, list(range(X.shape[0])), [f"x{j}" for j in range(X.shape[1])]
        raise ValueError("Unsupported JSON structure for candidate pool.")

    # CSV format
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        if not rows or reader.fieldnames is None:
            raise ValueError(f"Candidate CSV '{path}' is empty or missing headers.")
        headers = list(reader.fieldnames)
        if feature_cols is not None:
            fnames = list(feature_cols)
        else:
            fnames = [h for h in headers if h != id_col and _is_float(rows[0][h])]
        if not fnames:
            raise ValueError(f"No numeric feature columns found in '{path}'.")
        X = np.array([[float(r[c]) for c in fnames] for r in rows], dtype=np.float64)
        ids = [r[id_col] if id_col in r and r[id_col] != "" else i for i, r in enumerate(rows)]
        return X, ids, fnames


def load_observations(
    path: str,
    feature_names: Sequence[str],
    target_col: str = "y",
) -> Tuple[np.ndarray, np.ndarray]:
    """Load observed points (X_obs, y_obs) from CSV or JSON.

    Supported JSON shapes:
    - ``{"X": [[...], ...], "y": [...]}``
    - ``[{"x0": ..., "x1": ..., "y": ...}, ...]``
    """
    fmt = _detect_format(path)
    if fmt == "json":
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            if "X" not in data or target_col not in data:
                if "X" in data and "y" in data:
                    target_key = "y"
                else:
                    raise ValueError(f"Observed JSON object must contain 'X' and '{target_col}'.")
            else:
                target_key = target_col
            X = np.asarray(data["X"], dtype=np.float64)
            y = np.asarray(data[target_key], dtype=np.float64).reshape(-1)
            if X.ndim == 1:
                X = X[None, :]
            return X, y
        if isinstance(data, list):
            if len(data) == 0:
                return np.empty((0, len(feature_names)), dtype=np.float64), np.empty(0, dtype=np.float64)
            if isinstance(data[0], dict):
                X = np.array([[float(row[k]) for k in feature_names] for row in data], dtype=np.float64)
                y = np.array([float(row[target_col]) for row in data], dtype=np.float64)
                return X, y
        raise ValueError("Unsupported JSON structure for observations.")

    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        if not rows or reader.fieldnames is None:
            return np.empty((0, len(feature_names)), dtype=np.float64), np.empty(0, dtype=np.float64)
        if target_col not in reader.fieldnames:
            raise ValueError(f"Target column '{target_col}' not found in '{path}' headers {reader.fieldnames}.")
        X = np.array([[float(r[c]) for c in feature_names] for r in rows], dtype=np.float64)
        y = np.array([float(r[target_col]) for r in rows], dtype=np.float64)
        return X, y


def format_recommendation_json(
    rec: BatchRecommendation,
    X_cand: np.ndarray,
    ids: Sequence[Any],
    feature_names: Sequence[str],
    variant: str,
    feature_map: str,
) -> str:
    recs: List[Dict[str, Any]] = []
    for rank, (idx, score) in enumerate(zip(rec.indices.tolist(), rec.scores.tolist()), start=1):
        entry: Dict[str, Any] = {
            "rank": int(rank),
            "index": int(idx),
            "id": ids[int(idx)],
            "score": float(score),
            "features": {fname: float(val) for fname, val in zip(feature_names, X_cand[int(idx)].tolist())},
        }
        if rec.predictive_std is not None:
            entry["predictive_std"] = float(rec.predictive_std[rank - 1])
        recs.append(entry)

    payload: Dict[str, Any] = {
        "variant": variant,
        "feature_map": feature_map,
        "batch_size": int(rec.indices.size),
        "c_t": float(rec.c_t),
        "eps_hat": float(rec.eps_hat),
        "diversity": float(rec.diversity),
        "mean_hyp_angle_deg": float(rec.mean_hyp_angle_deg),
        "recommendations": recs,
    }
    return json.dumps(payload, indent=2)


def format_recommendation_csv(
    rec: BatchRecommendation,
    X_cand: np.ndarray,
    ids: Sequence[Any],
    feature_names: Sequence[str],
) -> str:
    buf = io.StringIO()
    fieldnames = ["rank", "index", "id", "score", "predictive_std"] + list(feature_names)
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for rank, (idx, score) in enumerate(zip(rec.indices.tolist(), rec.scores.tolist()), start=1):
        row: Dict[str, Any] = {
            "rank": int(rank),
            "index": int(idx),
            "id": ids[int(idx)],
            "score": f"{float(score):.6f}",
            "predictive_std": (
                f"{float(rec.predictive_std[rank - 1]):.6f}" if rec.predictive_std is not None else "0.000000"
            ),
        }
        for fname, val in zip(feature_names, X_cand[int(idx)].tolist()):
            row[fname] = f"{float(val):.6f}"
        writer.writerow(row)
    return buf.getvalue()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bol-opt",
        description="Traveling Light (BOL) parallel Bayesian optimization CLI (arXiv:2612.18909).",
    )
    parser.add_argument("--candidates", required=True, help="Path to candidate pool (.csv or .json).")
    parser.add_argument("--observed", default=None, help="Optional path to observed points + target (.csv or .json).")
    parser.add_argument("--batch-size", "-q", type=int, default=8, help="Batch size q to recommend (default: 8).")
    parser.add_argument(
        "--feature-map",
        choices=("rff", "poly"),
        default="rff",
        help="Weight-space feature map: rff (Eq. 7) or poly (Eqs. 5-6) (default: rff).",
    )
    parser.add_argument(
        "--variant",
        choices=("vanilla", "adapt", "div", "adapt_div"),
        default="adapt_div",
        help="BOL variant (default: adapt_div).",
    )
    parser.add_argument("--noise-std", type=float, default=0.15, help="Observation noise std sigma (default: 0.15).")
    parser.add_argument("--prior-var", type=float, default=1.0, help="Prior weight variance (default: 1.0).")
    parser.add_argument("--inflation-c", type=float, default=0.5, help="Base/fallback inflation c (default: 0.5).")
    parser.add_argument("--c-max", type=float, default=None, help="Optional cap on adaptive c_t.")
    parser.add_argument("--num-features", type=int, default=256, help="Number of RFF features D (default: 256).")
    parser.add_argument("--lengthscale", type=float, default=1.5, help="RFF kernel lengthscale (default: 1.5).")
    parser.add_argument("--kernel", choices=("rbf", "matern32", "matern52"), default="rbf", help="RFF kernel.")
    parser.add_argument("--poly-degree", type=int, default=2, help="Polynomial degree m for 'poly' map (default: 2).")
    parser.add_argument("--feature-cols", default=None, help="Comma-separated feature column names.")
    parser.add_argument("--id-col", default="id", help="Optional candidate ID column name (default: id).")
    parser.add_argument("--target-col", default="y", help="Target column name in observed file (default: y).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument("--format", choices=("json", "csv"), default="json", help="Output format (default: json).")
    parser.add_argument("--output", "-o", default=None, help="Optional output file path (stdout if omitted).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    feature_cols = [c.strip() for c in args.feature_cols.split(",") if c.strip()] if args.feature_cols else None
    X_cand, ids, feature_names = load_candidates(args.candidates, feature_cols=feature_cols, id_col=args.id_col)

    opt = BOLOptimizer(
        feature_map=args.feature_map,
        variant=args.variant,
        noise_std=args.noise_std,
        prior_var=args.prior_var,
        inflation_c=args.inflation_c,
        c_max=args.c_max,
        num_features=args.num_features,
        lengthscale=args.lengthscale,
        kernel=args.kernel,
        poly_degree=args.poly_degree,
        seed=args.seed,
    )

    if args.observed is not None:
        X_obs, y_obs = load_observations(args.observed, feature_names=feature_names, target_col=args.target_col)
        if X_obs.shape[0] > 0:
            opt.fit(X_obs, y_obs)

    rec = opt.ask(X_cand, batch_size=args.batch_size)

    if args.format == "json":
        text = format_recommendation_json(
            rec=rec,
            X_cand=X_cand,
            ids=ids,
            feature_names=feature_names,
            variant=args.variant,
            feature_map=args.feature_map,
        )
    else:
        text = format_recommendation_csv(
            rec=rec,
            X_cand=X_cand,
            ids=ids,
            feature_names=feature_names,
        )

    if args.output is not None:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text)
            if not text.endswith("\n"):
                fh.write("\n")
    else:
        sys.stdout.write(text)
        if not text.endswith("\n"):
            sys.stdout.write("\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
