from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import cli as offline_cli
from .scar import (
    PromptAuditRecord,
    Rollout,
    SCARCalibrationResult,
    SCARCalibrator,
    SCARConfig,
    normalize_answer,
    roc_auc,
    tpr_at_fpr,
)
from .structural_axis import axis_g_spec, extract_skeleton, format_skeleton


_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_FINAL_ANS_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer|solution|result)\s*(?:is|equals|=|:)\s*([^\n.;,]+)",
    re.IGNORECASE,
)
_GSM_HASH_RE = re.compile(r"####\s*([^\n]+)")
_LAST_NUM_RE = re.compile(r"-?\$?\d+(?:,\d{3})*(?:\.\d+)?%?")
_DEFAULT_OPENER: Optional[urllib.request.OpenerDirector] = None


def set_default_opener(opener: Optional[urllib.request.OpenerDirector]) -> None:
    """Optional hook to override the default urllib opener (used in offline HTTP tests)."""
    global _DEFAULT_OPENER
    _DEFAULT_OPENER = opener


@dataclass
class LivePromptSpec:
    """Prompt specification loaded for live endpoint auditing."""

    prompt_id: str
    prompt_text: str
    reference_answer: Optional[str] = None
    label: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], index: int = 0) -> "LivePromptSpec":
        prompt_id = str(data.get("prompt_id") or data.get("id") or f"prompt_{index:03d}")
        prompt_text = str(data.get("prompt_text") or data.get("prompt") or "")
        ref = data.get("reference_answer")
        if ref is None:
            ref = data.get("answer")
        if ref is None:
            ref = data.get("ground_truth")
        raw_label = data.get("label")
        label = None if raw_label is None else int(raw_label)
        meta = dict(data.get("metadata", {}))
        return cls(
            prompt_id=prompt_id,
            prompt_text=prompt_text,
            reference_answer=None if ref is None else str(ref),
            label=label,
            metadata=meta,
        )


@dataclass
class EndpointConfig:
    """Connection and sampling parameters for an OpenAI-compatible endpoint."""

    base_url: str
    model: str
    api_key: Optional[str] = None
    rollouts: int = 6
    temperature: float = 0.7
    max_tokens: int = 512
    timeout: float = 60.0
    request_logprobs: bool = True
    system_prompt: Optional[str] = (
        "Solve the problem step by step, showing your equations clearly, "
        "and conclude with 'Final answer: <value>'."
    )


def build_chat_completions_url(base_url: str) -> str:
    """Normalize an OpenAI / vLLM / Ollama base URL into a `/chat/completions` URL."""
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def extract_final_answer(text: str) -> str:
    """Heuristically extract the final answer string from a model rollout."""
    if not text or not text.strip():
        return ""

    boxed = _BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].strip()

    gsm = _GSM_HASH_RE.findall(text)
    if gsm:
        return gsm[-1].strip()

    explicit = _FINAL_ANS_RE.findall(text)
    if explicit:
        cand = explicit[-1].strip()
        # Strip trailing unit words if a clean number starts the phrase (e.g. "41 muffins").
        num_match = _LAST_NUM_RE.search(cand)
        if num_match:
            return num_match.group().strip()
        return cand

    nums = _LAST_NUM_RE.findall(text)
    if nums:
        return nums[-1].strip()

    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def extract_choice_logprobs(choice: Mapping[str, Any]) -> Optional[List[float]]:
    """Extract per-token logprobs from an OpenAI / vLLM / Ollama choice payload."""
    lp_obj = choice.get("logprobs")
    if not isinstance(lp_obj, Mapping):
        return None

    # Standard OpenAI Chat Completions format: {"content": [{"token": ..., "logprob": -0.1}, ...]}
    content = lp_obj.get("content")
    if isinstance(content, list):
        vals: List[float] = []
        for item in content:
            if isinstance(item, Mapping) and item.get("logprob") is not None:
                val = float(item["logprob"])
                if math.isfinite(val):
                    vals.append(val)
        return vals if vals else None

    # Legacy completions / some vLLM adapters: {"token_logprobs": [-0.1, -0.2, ...]}
    tok_lps = lp_obj.get("token_logprobs")
    if isinstance(tok_lps, list):
        vals = [float(x) for x in tok_lps if x is not None and math.isfinite(float(x))]
        return vals if vals else None

    return None


def load_prompts(path: str) -> List[LivePromptSpec]:
    """Load prompts from JSONL, JSON list, or plain-text (one prompt per line)."""
    raw_text = Path(path).read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    if raw_text.startswith("["):
        data = json.loads(raw_text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON array in {path}")
        specs: List[LivePromptSpec] = []
        for idx, item in enumerate(data):
            if isinstance(item, str):
                specs.append(LivePromptSpec(prompt_id=f"prompt_{idx:03d}", prompt_text=item))
            elif isinstance(item, Mapping):
                specs.append(LivePromptSpec.from_dict(item, index=idx))
            else:
                raise ValueError(f"Unsupported prompt entry at index {idx} in {path}")
        return specs

    specs = []
    for idx, raw_line in enumerate(raw_text.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("{"):
            obj = json.loads(line)
            specs.append(LivePromptSpec.from_dict(obj, index=idx))
        else:
            specs.append(LivePromptSpec(prompt_id=f"prompt_{idx:03d}", prompt_text=line))
    return specs


class OpenAICompatibleClient:
    """Zero-dependency HTTP client for OpenAI / vLLM / Ollama `/v1/chat/completions`."""

    def __init__(
        self,
        config: EndpointConfig,
        opener: Optional[urllib.request.OpenerDirector] = None,
    ) -> None:
        self.config = config
        self.url = build_chat_completions_url(config.base_url)
        self._opener = opener
        self._server_rejected_logprobs = False

    def _post_json(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        if self._opener is not None:
            open_fn = self._opener.open
        elif _DEFAULT_OPENER is not None:
            open_fn = _DEFAULT_OPENER.open
        else:
            host = (urllib.parse.urlparse(self.url).hostname or "").lower()
            if host in ("127.0.0.1", "localhost", "::1"):
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                open_fn = opener.open
            else:
                open_fn = urllib.request.urlopen

        with open_fn(req, timeout=self.config.timeout) as resp:
            raw = resp.read().decode("utf-8")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object from {self.url}, got {type(parsed).__name__}")
        return parsed

    def sample_rollouts(self, prompt: LivePromptSpec, n_rollouts: Optional[int] = None) -> List[Rollout]:
        """Sample `n_rollouts` completions for `prompt`, gracefully handling missing logprobs."""
        target_n = self.config.rollouts if n_rollouts is None else int(n_rollouts)
        if target_n <= 0:
            raise ValueError("rollouts must be >= 1")

        messages: List[Dict[str, str]] = []
        if self.config.system_prompt:
            messages.append({"role": "system", "content": self.config.system_prompt})
        messages.append({"role": "user", "content": prompt.prompt_text})

        collected: List[Rollout] = []
        norm_ref = (
            normalize_answer(prompt.reference_answer)
            if prompt.reference_answer is not None
            else None
        )

        # Loop until `target_n` rollouts are gathered (works even on servers ignoring `n > 1`).
        attempt = 0
        max_attempts = target_n + 2
        while len(collected) < target_n and attempt < max_attempts:
            attempt += 1
            remaining = target_n - len(collected)
            payload: Dict[str, Any] = {
                "model": self.config.model,
                "messages": messages,
                "temperature": self.config.temperature,
                "max_tokens": self.config.max_tokens,
                "n": remaining,
            }
            if self.config.request_logprobs and not self._server_rejected_logprobs:
                payload["logprobs"] = True

            try:
                response = self._post_json(payload)
            except urllib.error.HTTPError as err:
                # Some endpoints reject the `logprobs` parameter with 400/422.
                if (
                    err.code in (400, 422)
                    and payload.get("logprobs") is True
                    and not self._server_rejected_logprobs
                ):
                    self._server_rejected_logprobs = True
                    payload.pop("logprobs", None)
                    response = self._post_json(payload)
                else:
                    raise

            choices = response.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError(f"Endpoint returned no choices for prompt {prompt.prompt_id!r}")

            for choice in choices:
                if len(collected) >= target_n:
                    break
                if not isinstance(choice, Mapping):
                    continue
                msg = choice.get("message")
                if isinstance(msg, Mapping):
                    text = str(msg.get("content") or "")
                else:
                    text = str(choice.get("text") or "")

                final_ans = extract_final_answer(text)
                is_correct = (
                    (normalize_answer(final_ans) == norm_ref)
                    if norm_ref is not None
                    else False
                )
                lps = extract_choice_logprobs(choice)
                collected.append(
                    Rollout(
                        text=text,
                        final_answer=final_ans,
                        is_correct=is_correct,
                        token_logprobs=lps,
                    )
                )

        return collected

    def sample_cohort(
        self, prompts: Sequence[LivePromptSpec], n_rollouts: Optional[int] = None
    ) -> List[PromptAuditRecord]:
        """Sample rollouts across all prompts and assemble `PromptAuditRecord`s."""
        records: List[PromptAuditRecord] = []
        for spec in prompts:
            rollouts = self.sample_rollouts(spec, n_rollouts=n_rollouts)
            meta = dict(spec.metadata)
            if spec.reference_answer is not None:
                meta["reference_answer"] = spec.reference_answer
            records.append(
                PromptAuditRecord(
                    prompt_id=spec.prompt_id,
                    prompt_text=spec.prompt_text,
                    rollouts=rollouts,
                    label=spec.label,
                    metadata=meta,
                )
            )
        return records


def _clean_float(val: float) -> Optional[float]:
    f = float(val)
    return None if not math.isfinite(f) else round(f, 6)


def _risk_tier(z_score: float) -> str:
    if z_score >= 0.75:
        return "HIGH"
    if z_score >= 0.0:
        return "MEDIUM"
    return "LOW"


def build_contamination_report(
    records: Sequence[PromptAuditRecord],
    endpoint_meta: Optional[Mapping[str, Any]] = None,
    weighting: str = "consensus_precision",
    config: Optional[SCARConfig] = None,
    tau_struct: float = 0.25,
) -> Dict[str, Any]:
    """Run SCAR-Cal + SCAR+G on sampled records with automatic black-box degradation."""
    if not records:
        raise ValueError("Cannot build contamination report from empty records.")

    cfg = config or SCARConfig()
    g_spec = axis_g_spec(tau_struct=tau_struct)

    # Determine whether valid token logprobs were returned by the endpoint.
    total_rollouts = sum(len(r.rollouts) for r in records)
    rollouts_with_lp = sum(
        1
        for r in records
        for ro in r.rollouts
        if ro.token_logprobs is not None and len(ro.token_logprobs) > 0
    )
    logprobs_available = rollouts_with_lp > 0 and all(
        any(ro.token_logprobs is not None and len(ro.token_logprobs) > 0 for ro in r.rollouts)
        for r in records
    )

    if logprobs_available:
        scar_mode = "full"
        scar_g_mode = "full+g"
        degraded = False
    else:
        scar_mode = "blackbox"
        scar_g_mode = "blackbox+g"
        degraded = True

    cal_g = SCARCalibrator(
        mode=scar_g_mode,
        weighting=weighting,
        config=cfg,
        extra_axis_specs=g_spec,
    )
    res_g: SCARCalibrationResult = cal_g.fit_transform(records)

    cal_base = SCARCalibrator(
        mode=scar_mode,
        weighting=weighting,
        config=cfg,
        extra_axis_specs=g_spec,
    )
    res_base: SCARCalibrationResult = cal_base.fit_transform(
        records, precomputed_features=res_g.feature_matrix
    )

    cal_g_only = SCARCalibrator(
        axes=("G",),
        weighting=weighting,
        config=cfg,
        extra_axis_specs=g_spec,
    )
    res_g_only: SCARCalibrationResult = cal_g_only.fit_transform(
        records, precomputed_features=res_g.feature_matrix
    )

    # Standardize primary SCAR+G score across cohort for interpretable risk tiering.
    g_scores = res_g.scores
    g_mean = float(np.mean(g_scores))
    g_std = float(np.std(g_scores, ddof=0))

    ranking: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        primary_score = float(g_scores[idx])
        z_primary = (primary_score - g_mean) / g_std if g_std > cfg.eps else 0.0
        sample_skel = (
            format_skeleton(
                extract_skeleton(rec.rollouts[0].text, final_answer=rec.rollouts[0].final_answer)
            )
            if rec.rollouts
            else ""
        )
        answers = [normalize_answer(ro.final_answer) for ro in rec.rollouts]
        unique_answers = len(set(a for a in answers if a))
        entry: Dict[str, Any] = {
            "prompt_id": rec.prompt_id,
            "prompt_preview": (
                rec.prompt_text[:80] + "..." if len(rec.prompt_text) > 80 else rec.prompt_text
            ),
            "scar_plus_g_score": _clean_float(primary_score),
            "scar_cal_score": _clean_float(res_base.scores[idx]),
            "axis_g_score": _clean_float(res_g_only.scores[idx]),
            "cohort_z": _clean_float(z_primary),
            "risk_tier": _risk_tier(z_primary),
            "axis_scores": {
                ax: _clean_float(res_g.axis_scores[ax][idx]) for ax in cal_g.axes
            },
            "n_rollouts": len(rec.rollouts),
            "unique_answers": unique_answers,
            "sample_skeleton": sample_skel[:100],
        }
        if rec.label is not None:
            entry["label"] = int(rec.label)
        ranking.append(entry)

    ranking.sort(
        key=lambda item: (
            -(item["scar_plus_g_score"] if item["scar_plus_g_score"] is not None else -1e9),
            item["prompt_id"],
        )
    )
    for rank_idx, item in enumerate(ranking, start=1):
        item["rank"] = rank_idx

    report: Dict[str, Any] = {
        "endpoint": dict(endpoint_meta or {}),
        "audit": {
            "n_prompts": len(records),
            "total_rollouts": total_rollouts,
            "rollouts_with_logprobs": rollouts_with_lp,
            "logprobs_available": logprobs_available,
            "degraded_to_blackbox": degraded,
            "scar_cal_mode": scar_mode,
            "scar_plus_g_mode": scar_g_mode,
            "weighting": weighting,
            "scar_cal_active_axes": list(res_base.active_axes),
            "scar_plus_g_active_axes": list(res_g.active_axes),
            "scar_cal_weights": {k: round(float(v), 4) for k, v in res_base.axis_weights.items()},
            "scar_plus_g_weights": {k: round(float(v), 4) for k, v in res_g.axis_weights.items()},
        },
        "risk_summary": {
            "high_risk_count": sum(1 for item in ranking if item["risk_tier"] == "HIGH"),
            "medium_risk_count": sum(1 for item in ranking if item["risk_tier"] == "MEDIUM"),
            "low_risk_count": sum(1 for item in ranking if item["risk_tier"] == "LOW"),
        },
        "risk_ranking": ranking,
    }

    # Strictly post-hoc metrics if every record carries binary ground-truth labels.
    if all(r.label in (0, 1) for r in records):
        y_true = [int(r.label) for r in records if r.label is not None]
        if len(set(y_true)) == 2:
            scar_auc = roc_auc(y_true, res_base.scores)
            scar_g_auc = roc_auc(y_true, res_g.scores)
            g_only_auc = roc_auc(y_true, res_g_only.scores)
            per_axis_auc = {
                ax: round(roc_auc(y_true, res_g.axis_scores[ax]), 4) for ax in res_g.active_axes
            }
            report["metrics"] = {
                "scar_cal_roc_auc": round(scar_auc, 4),
                "scar_cal_tpr_at_5fpr": round(tpr_at_fpr(y_true, res_base.scores, 0.05), 4),
                "scar_plus_g_roc_auc": round(scar_g_auc, 4),
                "scar_plus_g_tpr_at_5fpr": round(tpr_at_fpr(y_true, res_g.scores, 0.05), 4),
                "axis_g_only_roc_auc": round(g_only_auc, 4),
                "recovery_delta_auc": round(scar_g_auc - scar_auc, 4),
                "per_axis_roc_auc": per_axis_auc,
            }

    return report


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render a clean, readable Markdown contamination audit report."""
    ep = report.get("endpoint", {})
    audit = report["audit"]
    risk = report["risk_summary"]
    ranking = report["risk_ranking"]

    lines: List[str] = [
        "# SCAR+G Live Contamination Audit Report",
        "",
        "## Endpoint & Mode Summary",
        "",
        f"- **Endpoint**: `{ep.get('url', 'N/A')}`",
        f"- **Model**: `{ep.get('model', 'N/A')}`",
        f"- **Prompts / Rollouts**: `{audit['n_prompts']}` prompts (`{audit['total_rollouts']}` rollouts)",
        f"- **Token Logprobs Returned**: `{audit['rollouts_with_logprobs']}/{audit['total_rollouts']}` "
        f"(`logprobs_available={audit['logprobs_available']}`)",
        f"- **Active Modes**: `SCAR-Cal={audit['scar_cal_mode']}` | `SCAR+G={audit['scar_plus_g_mode']}`",
    ]

    if audit["degraded_to_blackbox"]:
        lines.append(
            "- **Mode Note**: Endpoint omitted token logprobs; seamlessly degraded to "
            "`blackbox+g` (`C + A + G`)."
        )

    lines.extend(
        [
            f"- **Risk Distribution**: `{risk['high_risk_count']}` HIGH | "
            f"`{risk['medium_risk_count']}` MEDIUM | `{risk['low_risk_count']}` LOW",
            "",
            "## Label-Free Axis Weights (`SCAR+G`)",
            "",
            "| Axis | Weight |",
            "|---|---:|",
        ]
    )
    for ax, w in audit["scar_plus_g_weights"].items():
        lines.append(f"| `{ax}` | `{w:.4f}` |")

    if "metrics" in report:
        m = report["metrics"]
        lines.extend(
            [
                "",
                "## Post-Hoc Benchmark Evaluation (Labeled Cohort)",
                "",
                "| Method | ROC-AUC | TPR@5%FPR |",
                "|---|---:|---:|",
                f"| `SCAR-Cal ({audit['scar_cal_mode']})` | `{m['scar_cal_roc_auc']:.4f}` | "
                f"`{m['scar_cal_tpr_at_5fpr']:.4f}` |",
                f"| `SCAR+G ({audit['scar_plus_g_mode']})` | `{m['scar_plus_g_roc_auc']:.4f}` | "
                f"`{m['scar_plus_g_tpr_at_5fpr']:.4f}` |",
                f"| `Axis G only` | `{m['axis_g_only_roc_auc']:.4f}` | — |",
                "",
                f"- **SCAR+G Delta AUC**: `{m['recovery_delta_auc']:+.4f}`",
            ]
        )

    lines.extend(
        [
            "",
            "## Per-Prompt Contamination Risk Ranking",
            "",
            "| Rank | Prompt ID | Tier | SCAR+G | SCAR-Cal | Axis G | Unique Ans |",
            "|---:|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in ranking:
        sg = "N/A" if row["scar_plus_g_score"] is None else f"{row['scar_plus_g_score']:.4f}"
        sc = "N/A" if row["scar_cal_score"] is None else f"{row['scar_cal_score']:.4f}"
        ag = "N/A" if row["axis_g_score"] is None else f"{row['axis_g_score']:.4f}"
        lines.append(
            f"| {row['rank']} | `{row['prompt_id']}` | **{row['risk_tier']}** | "
            f"`{sg}` | `{sc}` | `{ag}` | {row['unique_answers']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_live_audit(
    prompts: Sequence[LivePromptSpec],
    endpoint_config: EndpointConfig,
    weighting: str = "consensus_precision",
    scar_config: Optional[SCARConfig] = None,
    tau_struct: float = 0.25,
) -> Tuple[List[PromptAuditRecord], Dict[str, Any], str]:
    """Sample live rollouts from an OpenAI-compatible endpoint and generate JSON + MD reports."""
    t0 = time.perf_counter()
    client = OpenAICompatibleClient(endpoint_config)
    records = client.sample_cohort(prompts)
    elapsed = round(time.perf_counter() - t0, 4)

    ep_meta = {
        "base_url": endpoint_config.base_url,
        "url": client.url,
        "model": endpoint_config.model,
        "rollouts_per_prompt": endpoint_config.rollouts,
        "temperature": endpoint_config.temperature,
        "sampling_seconds": elapsed,
    }
    report = build_contamination_report(
        records=records,
        endpoint_meta=ep_meta,
        weighting=weighting,
        config=scar_config,
        tau_struct=tau_struct,
    )
    markdown = render_markdown_report(report)
    return records, report, markdown


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scar-audit",
        description=(
            "Live SCAR / SCAR+G contamination auditor for OpenAI-compatible, vLLM, "
            "and Ollama /v1/chat/completions endpoints."
        ),
    )
    from . import __version__

    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--base-url",
        required=True,
        help="Base URL of OpenAI-compatible endpoint (e.g. http://localhost:8000/v1).",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model identifier passed to /v1/chat/completions.",
    )
    parser.add_argument(
        "--prompts",
        required=True,
        help="Path to prompts file (JSONL, JSON array, or plain text one prompt per line).",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable holding optional Bearer API key (default: OPENAI_API_KEY).",
    )
    parser.add_argument(
        "--rollouts",
        type=int,
        default=6,
        help="Number of rollouts to sample per prompt (default: 6).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Max completion tokens per rollout (default: 512).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="HTTP timeout in seconds per request (default: 60.0).",
    )
    parser.add_argument(
        "--no-logprobs",
        action="store_true",
        help="Do not request token logprobs (force pure blackbox+g mode).",
    )
    parser.add_argument(
        "--weighting",
        choices=("consensus_precision", "equal"),
        default="consensus_precision",
        help="Label-free SCAR-Cal axis weighting strategy (default: consensus_precision).",
    )
    parser.add_argument(
        "--tau-struct",
        type=float,
        default=0.25,
        help="Axis G structural medoid radius (default: 0.25).",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path to write JSON contamination report.",
    )
    parser.add_argument(
        "--output-md",
        default=None,
        help="Optional path to write Markdown contamination report.",
    )
    parser.add_argument(
        "--save-rollouts",
        default=None,
        help="Optional path to save sampled PromptAuditRecord cohort as JSONL.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress printing the Markdown report to stdout when output paths are provided.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    prompts = load_prompts(args.prompts)
    if not prompts:
        raise ValueError(f"No prompts found in {args.prompts}")

    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    ep_cfg = EndpointConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        rollouts=args.rollouts,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        request_logprobs=(not args.no_logprobs),
    )

    records, report, markdown = run_live_audit(
        prompts=prompts,
        endpoint_config=ep_cfg,
        weighting=args.weighting,
        tau_struct=args.tau_struct,
    )

    if args.save_rollouts:
        offline_cli.write_jsonl(args.save_rollouts, [r.to_dict() for r in records])

    if args.output_json:
        out_j = Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.output_md:
        out_m = Path(args.output_md)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(markdown, encoding="utf-8")

    if not args.quiet or (args.output_json is None and args.output_md is None):
        sys.stdout.write(markdown)

    return 0


def scar_audit_entrypoint(argv: Optional[Sequence[str]] = None) -> int:
    """Unified `scar-audit` console entrypoint supporting live endpoints and offline JSONL.

    Usage:
      - `scar-audit --base-url http://localhost:8000/v1 --model ... --prompts ...` (live)
      - `scar-audit live --base-url ...` (live)
      - `scar-audit --input cohort.jsonl --mode full+g` (offline JSONL)
      - `scar-audit offline --input cohort.jsonl --mode full+g` (offline JSONL)
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return main(["--help"])
    first = args[0]
    if first == "live":
        return main(args[1:])
    if first in ("offline", "jsonl"):
        return offline_cli.main(args[1:])
    if "--input" in args or "-i" in args:
        return offline_cli.main(args)
    return main(args)


if __name__ == "__main__":
    raise SystemExit(scar_audit_entrypoint())
