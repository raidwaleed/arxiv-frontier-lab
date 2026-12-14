from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .scar import (
    PromptAuditRecord,
    SCARCalibrationResult,
    SCARCalibrator,
    SCARConfig,
    roc_auc,
    tpr_at_fpr,
)
from .structural_axis import axis_g_spec


def load_jsonl(path: str) -> List[PromptAuditRecord]:
    """Load PromptAuditRecord instances from a JSONL file."""
    records: List[PromptAuditRecord] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            records.append(PromptAuditRecord.from_dict(obj))
    return records


def _clean_float(val: float) -> Optional[float]:
    f = float(val)
    return None if not math.isfinite(f) else f


def write_jsonl(path: Optional[str], rows: Iterable[Dict[str, Any]]) -> None:
    """Write audit result dicts as JSONL to `path` (or stdout if path is None)."""
    if path is None:
        for row in rows:
            sys.stdout.write(json.dumps(row, sort_keys=True) + "\n")
        return

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def audit_records(
    records: Sequence[PromptAuditRecord],
    mode: str = "full",
    weighting: str = "consensus_precision",
    config: Optional[SCARConfig] = None,
    tau_struct: float = 0.25,
    include_features: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run label-free SCAR / SCAR+G audit on a cohort and build rows + summary."""
    if not records:
        raise ValueError("Input JSONL contains no audit records.")

    extra_specs = axis_g_spec(tau_struct=tau_struct)
    calibrator = SCARCalibrator(
        mode=mode,
        weighting=weighting,
        config=config or SCARConfig(),
        extra_axis_specs=extra_specs,
    )
    res: SCARCalibrationResult = calibrator.fit_transform(records)

    rows: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        row: Dict[str, Any] = {
            "prompt_id": rec.prompt_id,
            "scar_score": _clean_float(res.scores[idx]),
            "axis_scores": {
                ax: _clean_float(res.axis_scores[ax][idx]) for ax in calibrator.axes
            },
        }
        if rec.label is not None:
            row["label"] = int(rec.label)
        if include_features:
            row["features"] = {
                fname: _clean_float(col[idx])
                for fname, col in sorted(res.feature_matrix.items())
            }
        rows.append(row)

    summary: Dict[str, Any] = {
        "n_records": len(records),
        "mode": mode,
        "weighting": weighting,
        "axes": list(calibrator.axes),
        "active_axes": list(res.active_axes),
        "axis_weights": {k: float(v) for k, v in res.axis_weights.items()},
        "axis_coherence": {k: float(v) for k, v in res.axis_coherence.items()},
        "axis_consensus": {k: float(v) for k, v in res.axis_consensus.items()},
        "score_summary": {
            "mean": float(np.mean(res.scores)),
            "std": float(np.std(res.scores)),
            "min": float(np.min(res.scores)),
            "median": float(np.median(res.scores)),
            "max": float(np.max(res.scores)),
        },
    }

    # If all records carry binary labels, compute evaluation metrics (strictly post-hoc!).
    if all(r.label in (0, 1) for r in records):
        y_true = [int(r.label) for r in records if r.label is not None]
        if len(set(y_true)) == 2:
            per_axis_auc: Dict[str, float] = {}
            for ax in res.active_axes:
                per_axis_auc[ax] = roc_auc(y_true, res.axis_scores[ax])
            summary["metrics"] = {
                "roc_auc": roc_auc(y_true, res.scores),
                "tpr_at_5fpr": tpr_at_fpr(y_true, res.scores, target_fpr=0.05),
                "per_axis_roc_auc": per_axis_auc,
            }

    return rows, summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scar-audit",
        description=(
            "SCAR / SCAR+G label-free RL membership inference auditor "
            "(arXiv:2612.18954 + Axis G symbolic skeleton extension)."
        ),
    )
    from . import __version__

    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Path to input JSONL file of prompt audit records.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional output JSONL path (defaults to stdout).",
    )
    parser.add_argument(
        "--mode",
        choices=("full", "blackbox", "full+g", "blackbox+g"),
        default="full",
        help="Audit axis mode (default: full = S+C+A+R; blackbox = C+A; +g adds Axis G).",
    )
    parser.add_argument(
        "--weighting",
        choices=("consensus_precision", "equal"),
        default="consensus_precision",
        help="Label-free axis aggregation weighting (default: consensus_precision).",
    )
    parser.add_argument("--tau-low", type=float, default=-2.0, help="Axis S low-logprob threshold.")
    parser.add_argument(
        "--tau-high", type=float, default=-0.05, help="Axis R near-certain logprob threshold."
    )
    parser.add_argument(
        "--tau-dist", type=float, default=0.35, help="Axis C medoid edit-distance radius."
    )
    parser.add_argument(
        "--tau-struct", type=float, default=0.25, help="Axis G structural medoid radius."
    )
    parser.add_argument(
        "--include-features",
        action="store_true",
        help="Include raw signature values in each output JSONL record.",
    )
    parser.add_argument(
        "--summary-json",
        default=None,
        help="Optional path to write cohort audit summary JSON.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress human-readable audit summary on stderr.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    records = load_jsonl(args.input)
    cfg = SCARConfig(
        tau_low=args.tau_low,
        tau_high=args.tau_high,
        tau_dist=args.tau_dist,
    )
    rows, summary = audit_records(
        records=records,
        mode=args.mode,
        weighting=args.weighting,
        config=cfg,
        tau_struct=args.tau_struct,
        include_features=args.include_features,
    )

    write_jsonl(args.output, rows)

    if args.summary_json:
        summary_path = Path(args.summary_json)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, sort_keys=True)
            fh.write("\n")

    if not args.quiet:
        weights_str = ", ".join(
            f"{k}={v:.3f}" for k, v in summary["axis_weights"].items()
        )
        msg = (
            f"[SCAR-Audit] records={summary['n_records']} mode={summary['mode']} "
            f"weights=({weights_str})"
        )
        if "metrics" in summary:
            m = summary["metrics"]
            msg += (
                f" | ROC-AUC={m['roc_auc']:.4f} "
                f"TPR@5%FPR={m['tpr_at_5fpr']:.4f}"
            )
        sys.stderr.write(msg + "\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
