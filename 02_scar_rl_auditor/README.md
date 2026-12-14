# SCAR RL Auditor (`arXiv:2612.18954`) + Axis G Structural Extension (`scar-audit`)

Pure Python + NumPy/SciPy implementation of **SCAR** (*"The Scar of RL: Membership Inference Attack for Reasoning Models"*, arXiv:2612.18954), together with:
1. A novel **Axis G (Structural / Symbolic Skeleton Collapse)** extension designed to close the paper's Section 8.3 collapse under heavy paraphrases and cover-story rewrites with resampled numbers.
2. A zero-dependency **Live Endpoint Auditor (`live_auditor.py`)** packaged as installable `scar-audit` (`pyproject.toml`) that audits any OpenAI-compatible, vLLM, or Ollama `/v1/chat/completions` endpoint and generates JSON + Markdown contamination reports with automatic degradation to `blackbox+g` when logprobs are omitted.

## Files

- `scar_audit/`: Installable Python package (`__init__.py`, `scar.py`, `structural_axis.py`, `live_auditor.py`, `cli.py`) — clean namespaced layout with zero flat `.py` files in built wheels:
  - `scar_audit/scar.py`: Core dataclasses (`Rollout`, `PromptAuditRecord`), all **15 SCAR signatures** across 4 axes (`S`, `C`, `A`, `R`), exact Myers bit-parallel normalized Levenshtein distance, center-star aligned token entropy, label-free `SCAR-Cal` balanced z-score calibration with consensus + Otsu mixture-precision weighting, pure black-box mode (`C + A`), and pure NumPy/SciPy `roc_curve`, `roc_auc`, and `tpr_at_fpr`.
  - `scar_audit/structural_axis.py`: Novel **Axis G** (`extract_skeleton`, `structural_distance`, `extract_axis_g`, `build_scar_plus_g_calibrator`). Canonicalizes numeric literals to `NUM_0, NUM_1, ...` and algebraic variables to `VAR_0, VAR_1, ...`, preserves operator/equation/step structure while stripping cover-story prose, and measures cross-rollout structural similarity, medoid concentration, and aligned skeleton entropy.
  - `scar_audit/live_auditor.py`: Zero-dependency (`urllib.request`) live OpenAI / vLLM / Ollama `/v1/chat/completions` rollout sampler and contamination reporter (`OpenAICompatibleClient`, `run_live_audit`, `build_contamination_report`, `render_markdown_report`, `scar_audit_entrypoint`). Automatically extracts token logprobs when returned, retries without `logprobs` if rejected by an endpoint, seamlessly degrades to `blackbox+g` (`C + A + G`), and outputs per-prompt risk rankings in JSON and Markdown.
  - `scar_audit/cli.py`: Offline JSONL audit CLI supporting `full` (`S+C+A+R`), `blackbox` (`C+A`), `full+g` (`S+C+A+R+G`), and `blackbox+g` (`C+A+G`) modes, optional feature export, and post-hoc cohort summaries.
- `scar.py`, `structural_axis.py`, `live_auditor.py`, `cli.py`: Thin backward-compatible re-export shims forwarding imports and CLI entrypoints to `scar_audit.*`.
- `pyproject.toml`: PEP 621 installable package definition for `scar-audit` (SPDX `license = "MIT"`, `packages = ["scar_audit"]`) exposing `scar-audit` and `scar-audit-jsonl` console scripts.
- `demo.py`: Self-contained synthetic benchmark (<2s) exposing `run_demo() -> dict` across (1) verbatim prompts, (2) heavy paraphrases, and (3) cover-story rewrites with resampled numbers — reproducing vanilla SCAR's §8.3 collapse toward ~0.50 ROC-AUC and quantifying label-free recovery with `SCAR+G`.
- `test_lab.py`: Comprehensive `unittest` suite covering all 15 SCAR signatures, Myers edit distance exactness, label-free invariance, black-box mode, Axis G invariance, offline CLI, live `http.server` OpenAI mock integration tests (both with logprobs and without logprobs / HTTP 400 fallback), `scar_audit` package namespace & SPDX `pyproject.toml` validation, and benchmark assertions.

## Signature Overview (15 SCAR + 4 Axis G)

Every signature is oriented so that **higher = stronger RL membership signal ("scar")**:

| Axis | Signatures | Requires Logprobs? |
|---|---|---|
| **S — Self-sharpening (5)** | `s_mink_20_mean`, `s_neg_low_prob_frac` (`< tau_low`), `s_median_logprob`, `s_final_quarter_logprob`, `s_neg_within_iqr` | Yes |
| **C — Trajectory collapse (3)** | `c_neg_closest_pair_dist`, `c_neg_aligned_token_entropy`, `c_medoid_ball_frac` (`<= tau_dist`) | No (black-box) |
| **A — Answer saturation (4)** | `a_solved_at_least_once`, `a_solved_every_time`, `a_modal_correct_mass`, `a_top2_margin` (`p(a1) - p(a2)`) | No (black-box) |
| **R — Rollout-sharpening (3)** | `r_neg_max_median_gap`, `r_neg_near_certain_mad`, `r_neg_rollout_mean_std` | Yes |
| **G — Structural collapse (4, novel)** | `g_mean_struct_sim`, `g_closest_pair_struct_sim`, `g_medoid_struct_ball_frac` (`<= tau_struct`), `g_neg_skeleton_entropy` | No (black-box) |

## Quickstart

```bash
# Install locally as `scar-audit` (Python 3.9+, NumPy, SciPy only)
pip install -e /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/02_scar_rl_auditor

# Live audit against any OpenAI-compatible / vLLM / Ollama endpoint
scar-audit \
  --base-url http://localhost:8000/v1 \
  --model Qwen/Qwen2.5-Math-7B-Instruct \
  --api-key-env OPENAI_API_KEY \
  --prompts prompts.jsonl \
  --rollouts 6 \
  --output-json contamination_report.json \
  --output-md contamination_report.md

# Offline JSONL cohort audit
scar-audit --input cohort.jsonl --output audit.jsonl --mode full+g --summary-json summary.json

# Run the full test suite (includes live stdlib http.server integration tests)
python3 -m unittest discover -s /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/02_scar_rl_auditor -v

# Run the synthetic rewrite collapse & SCAR+G recovery benchmark
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/02_scar_rl_auditor/demo.py
```

## Benchmark Summary (`demo.py`, N=80 prompts/condition, K=6 rollouts)

| Condition | SCAR (`S+C+A+R`) ROC-AUC | SCAR-BB (`C+A`) ROC-AUC | SCAR+G ROC-AUC | SCAR-BB+G ROC-AUC | Axis G Only |
|---|---:|---:|---:|---:|---:|
| Verbatim prompts | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9988 |
| Heavy paraphrases | 0.7406 | 0.7025 | 0.8731 (+0.1325) | 0.9444 (+0.2419) | 0.9788 |
| Cover-story rewrites + resampled numbers (§8.3) | 0.5750 | 0.5756 | 0.7994 (+0.2244) | 0.8600 (+0.2844) | 0.9844 |
