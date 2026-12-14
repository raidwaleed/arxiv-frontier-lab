from __future__ import annotations

import difflib
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?|[^\s\w]", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")

AXIS_S_FEATURES: Tuple[str, ...] = (
    "s_mink_20_mean",
    "s_neg_low_prob_frac",
    "s_median_logprob",
    "s_final_quarter_logprob",
    "s_neg_within_iqr",
)

AXIS_C_FEATURES: Tuple[str, ...] = (
    "c_neg_closest_pair_dist",
    "c_neg_aligned_token_entropy",
    "c_medoid_ball_frac",
)

AXIS_A_FEATURES: Tuple[str, ...] = (
    "a_solved_at_least_once",
    "a_solved_every_time",
    "a_modal_correct_mass",
    "a_top2_margin",
)

AXIS_R_FEATURES: Tuple[str, ...] = (
    "r_neg_max_median_gap",
    "r_neg_near_certain_mad",
    "r_neg_rollout_mean_std",
)

CORE_AXIS_FEATURES: Dict[str, Tuple[str, ...]] = {
    "S": AXIS_S_FEATURES,
    "C": AXIS_C_FEATURES,
    "A": AXIS_A_FEATURES,
    "R": AXIS_R_FEATURES,
}

ALL_SCAR_FEATURES: Tuple[str, ...] = (
    AXIS_S_FEATURES + AXIS_C_FEATURES + AXIS_A_FEATURES + AXIS_R_FEATURES
)


@dataclass
class Rollout:
    """Single sampled reasoning rollout for a prompt."""

    text: str
    final_answer: str
    is_correct: bool
    token_logprobs: Optional[Sequence[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "final_answer": self.final_answer,
            "is_correct": bool(self.is_correct),
            "token_logprobs": (
                None if self.token_logprobs is None else [float(x) for x in self.token_logprobs]
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Rollout":
        raw_lp = data.get("token_logprobs")
        logprobs = None if raw_lp is None else [float(x) for x in raw_lp]
        return cls(
            text=str(data.get("text", "")),
            final_answer=str(data.get("final_answer", "")),
            is_correct=bool(data.get("is_correct", False)),
            token_logprobs=logprobs,
        )


@dataclass
class PromptAuditRecord:
    """Prompt and its collection of sampled rollouts to audit for RL membership."""

    prompt_id: str
    prompt_text: str
    rollouts: Sequence[Rollout]
    label: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "prompt_id": self.prompt_id,
            "prompt_text": self.prompt_text,
            "rollouts": [r.to_dict() for r in self.rollouts],
        }
        if self.label is not None:
            out["label"] = int(self.label)
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PromptAuditRecord":
        rollouts = [Rollout.from_dict(r) for r in data.get("rollouts", [])]
        raw_label = data.get("label")
        label = None if raw_label is None else int(raw_label)
        metadata = dict(data.get("metadata", {}))
        return cls(
            prompt_id=str(data["prompt_id"]),
            prompt_text=str(data.get("prompt_text", "")),
            rollouts=rollouts,
            label=label,
            metadata=metadata,
        )


@dataclass
class SCARConfig:
    """Hyperparameters for SCAR feature extraction and SCAR-Cal aggregation."""

    mink_ratio: float = 0.20
    tau_low: float = -2.0
    tau_high: float = -0.05
    tau_dist: float = 0.35
    weight_floor: float = 0.05
    max_signal_cap: float = 0.95
    eps: float = 1e-8


def tokenize_text(text: str) -> List[str]:
    """Deterministic lowercase word/number/symbol tokenizer for trajectory text."""
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def normalize_answer(answer: str) -> str:
    """Canonicalize a final answer string for consensus counting."""
    s = _WHITESPACE_RE.sub(" ", str(answer).strip().lower())
    if s.startswith("$"):
        s = s[1:].strip()
    if s.endswith(".") and len(s) > 1:
        s = s[:-1].strip()
    try:
        val = float(s.replace(",", ""))
        if math.isfinite(val):
            if abs(val - round(val)) < 1e-9:
                return str(int(round(val)))
            return f"{val:.6g}"
    except ValueError:
        pass
    return s


def normalized_token_edit_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> float:
    """Exact normalized Levenshtein edit distance in [0, 1] via Myers' bit-parallel DP."""
    n = len(seq_a)
    m = len(seq_b)
    if n == 0 and m == 0:
        return 0.0
    if n == 0 or m == 0:
        return 1.0
    if seq_a == seq_b:
        return 0.0

    denom = float(n if n >= m else m)

    # Trim identical prefix and suffix before edit-distance computation.
    start = 0
    min_len = n if n < m else m
    while start < min_len and seq_a[start] == seq_b[start]:
        start += 1
    end_a = n
    end_b = m
    while end_a > start and end_b > start and seq_a[end_a - 1] == seq_b[end_b - 1]:
        end_a -= 1
        end_b -= 1

    a = seq_a[start:end_a]
    b = seq_b[start:end_b]
    la = len(a)
    lb = len(b)
    if la == 0:
        return float(lb) / denom
    if lb == 0:
        return float(la) / denom

    # Myers (1999) bit-parallel Levenshtein algorithm using Python arbitrary-precision ints.
    peq: Dict[str, int] = {}
    bit = 1
    for tok in a:
        peq[tok] = peq.get(tok, 0) | bit
        bit <<= 1

    all_ones = (1 << la) - 1
    high_bit = 1 << (la - 1)
    pv = all_ones
    mv = 0
    score = la

    for tok in b:
        eq = peq.get(tok, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | (~(xh | pv) & all_ones)
        mh = pv & xh
        if ph & high_bit:
            score += 1
        elif mh & high_bit:
            score -= 1
        ph = ((ph << 1) | 1) & all_ones
        mh = (mh << 1) & all_ones
        pv = mh | (~(xv | ph) & all_ones)
        mv = ph & xv

    return float(score) / denom


def pairwise_distance_matrix(
    sequences: Sequence[Sequence[str]],
    dist_fn: Callable[[Sequence[str], Sequence[str]], float] = normalized_token_edit_distance,
) -> np.ndarray:
    """Compute symmetric K x K pairwise distance matrix."""
    k = len(sequences)
    mat = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            d = float(dist_fn(sequences[i], sequences[j]))
            mat[i, j] = d
            mat[j, i] = d
    return mat


def _align_pair_to_center(
    center: Sequence[str], other: Sequence[str]
) -> Tuple[List[List[str]], List[str]]:
    """Align `other` onto `center` via SequenceMatcher opcodes for fast center-star MSA.

    Returns:
      - insertions: list of len(center) + 1 lists of tokens inserted before each center pos
      - mapped: list of len(center) tokens aligned to each center position (or '<GAP>')
    """
    n = len(center)
    insertions: List[List[str]] = [[] for _ in range(n + 1)]
    mapped: List[str] = ["<GAP>"] * n

    if n == len(other) and center == other:
        return insertions, list(center)

    matcher = difflib.SequenceMatcher(None, center, other, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                mapped[i1 + offset] = other[j1 + offset]
        elif tag == "replace":
            span_c = i2 - i1
            span_o = j2 - j1
            paired = span_c if span_c < span_o else span_o
            for offset in range(paired):
                mapped[i1 + offset] = other[j1 + offset]
            if span_o > span_c:
                insertions[i2].extend(other[j1 + paired : j2])
        elif tag == "insert":
            insertions[i1].extend(other[j1:j2])
        # "delete" leaves mapped[i1:i2] as "<GAP>".

    return insertions, mapped


def aligned_token_entropy(
    sequences: Sequence[Sequence[str]], medoid_idx: Optional[int] = None
) -> float:
    """Mean per-column Shannon entropy (nats) via center-star multiple sequence alignment."""
    k = len(sequences)
    if k < 2:
        return float("nan")
    if all(len(s) == 0 for s in sequences):
        return 0.0

    if medoid_idx is None:
        dist_mat = pairwise_distance_matrix(sequences)
        medoid_idx = int(np.argmin(dist_mat.sum(axis=1)))

    center = sequences[medoid_idx]
    n = len(center)

    # Align every sequence to the medoid center.
    all_insertions: List[List[List[str]]] = []
    all_mapped: List[List[str]] = []
    max_ins = [0] * (n + 1)

    for idx, seq in enumerate(sequences):
        if idx == medoid_idx:
            ins = [[] for _ in range(n + 1)]
            mapped = list(center)
        else:
            ins, mapped = _align_pair_to_center(center, seq)
        all_insertions.append(ins)
        all_mapped.append(mapped)
        for pos in range(n + 1):
            if len(ins[pos]) > max_ins[pos]:
                max_ins[pos] = len(ins[pos])

    # Build aligned columns across the K sequences.
    columns: List[List[str]] = []
    for pos in range(n + 1):
        for offset in range(max_ins[pos]):
            col = [
                all_insertions[s_idx][pos][offset]
                if offset < len(all_insertions[s_idx][pos])
                else "<GAP>"
                for s_idx in range(k)
            ]
            columns.append(col)
        if pos < n:
            columns.append([all_mapped[s_idx][pos] for s_idx in range(k)])

    if not columns:
        return 0.0

    entropies: List[float] = []
    inv_k = 1.0 / float(k)
    for col in columns:
        counts = Counter(col)
        h = 0.0
        for cnt in counts.values():
            p = cnt * inv_k
            if p > 0.0:
                h -= p * math.log(p)
        entropies.append(h)

    return float(np.mean(entropies))


def _valid_logprob_arrays(rollouts: Sequence[Rollout]) -> List[np.ndarray]:
    arrays: List[np.ndarray] = []
    for r in rollouts:
        if r.token_logprobs is not None and len(r.token_logprobs) > 0:
            arr = np.asarray(r.token_logprobs, dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            if arr.size > 0:
                arrays.append(arr)
    return arrays


def extract_axis_s(
    record: PromptAuditRecord, config: Optional[SCARConfig] = None
) -> Dict[str, float]:
    """Axis S (Self-sharpening, 5 signatures). Higher = stronger RL scar."""
    cfg = config or SCARConfig()
    arrays = _valid_logprob_arrays(record.rollouts)
    if not arrays:
        return {name: float("nan") for name in AXIS_S_FEATURES}

    mink_vals: List[float] = []
    low_fracs: List[float] = []
    medians: List[float] = []
    final_q_means: List[float] = []
    iqrs: List[float] = []

    for lp in arrays:
        n = lp.size
        k_low = max(1, int(math.ceil(cfg.mink_ratio * n)))
        sorted_lp = np.sort(lp)
        mink_vals.append(float(np.mean(sorted_lp[:k_low])))

        low_fracs.append(float(np.mean(lp < cfg.tau_low)))
        medians.append(float(np.median(lp)))

        q_start = int(0.75 * n)
        if q_start >= n:
            q_start = n - 1
        final_q_means.append(float(np.mean(lp[q_start:])))

        q75, q25 = np.percentile(lp, [75.0, 25.0])
        iqrs.append(float(q75 - q25))

    return {
        "s_mink_20_mean": float(np.mean(mink_vals)),
        "s_neg_low_prob_frac": -float(np.mean(low_fracs)),
        "s_median_logprob": float(np.mean(medians)),
        "s_final_quarter_logprob": float(np.mean(final_q_means)),
        "s_neg_within_iqr": -float(np.mean(iqrs)),
    }


def extract_axis_c(
    record: PromptAuditRecord, config: Optional[SCARConfig] = None
) -> Dict[str, float]:
    """Axis C (Trajectory collapse, 3 signatures, black-box). Higher = stronger RL scar."""
    cfg = config or SCARConfig()
    rollouts = record.rollouts
    k = len(rollouts)
    if k < 2:
        return {name: float("nan") for name in AXIS_C_FEATURES}

    token_seqs = [tokenize_text(r.text) for r in rollouts]
    dist_mat = pairwise_distance_matrix(token_seqs)

    # Closest-pair normalized edit distance across i < j.
    triu_i, triu_j = np.triu_indices(k, k=1)
    closest_pair_dist = float(np.min(dist_mat[triu_i, triu_j]))

    # Medoid and fraction of rollouts within tau_dist of medoid.
    medoid_idx = int(np.argmin(dist_mat.sum(axis=1)))
    medoid_dists = dist_mat[medoid_idx]
    medoid_ball_frac = float(np.mean(medoid_dists <= cfg.tau_dist))

    # Cross-rollout aligned token entropy.
    ent = aligned_token_entropy(token_seqs, medoid_idx=medoid_idx)

    return {
        "c_neg_closest_pair_dist": -closest_pair_dist,
        "c_neg_aligned_token_entropy": -ent,
        "c_medoid_ball_frac": medoid_ball_frac,
    }


def extract_axis_a(
    record: PromptAuditRecord, config: Optional[SCARConfig] = None
) -> Dict[str, float]:
    """Axis A (Answer saturation, 4 signatures, black-box). Higher = stronger RL scar."""
    _ = config
    rollouts = record.rollouts
    k = len(rollouts)
    if k == 0:
        return {name: float("nan") for name in AXIS_A_FEATURES}

    correct_flags = [bool(r.is_correct) for r in rollouts]
    solved_once = 1.0 if any(correct_flags) else 0.0
    solved_all = 1.0 if all(correct_flags) else 0.0

    norm_answers = [normalize_answer(r.final_answer) for r in rollouts]
    correct_answers = [ans for ans, ok in zip(norm_answers, correct_flags) if ok]
    if correct_answers:
        modal_correct_count = Counter(correct_answers).most_common(1)[0][1]
        modal_correct_mass = float(modal_correct_count) / float(k)
    else:
        modal_correct_mass = 0.0

    all_counts = Counter(norm_answers).most_common(2)
    p1 = float(all_counts[0][1]) / float(k) if len(all_counts) >= 1 else 0.0
    p2 = float(all_counts[1][1]) / float(k) if len(all_counts) >= 2 else 0.0
    top2_margin = p1 - p2

    return {
        "a_solved_at_least_once": solved_once,
        "a_solved_every_time": solved_all,
        "a_modal_correct_mass": modal_correct_mass,
        "a_top2_margin": top2_margin,
    }


def extract_axis_r(
    record: PromptAuditRecord, config: Optional[SCARConfig] = None
) -> Dict[str, float]:
    """Axis R (Rollout-sharpening, 3 signatures). Higher = stronger RL scar."""
    cfg = config or SCARConfig()
    arrays = _valid_logprob_arrays(record.rollouts)
    if len(arrays) < 2:
        return {name: float("nan") for name in AXIS_R_FEATURES}

    rollout_means = np.array([float(np.mean(lp)) for lp in arrays], dtype=np.float64)
    near_certain_fracs = np.array(
        [float(np.mean(lp >= cfg.tau_high)) for lp in arrays], dtype=np.float64
    )

    max_median_gap = float(np.max(rollout_means) - np.median(rollout_means))
    mad_near_certain = float(
        np.median(np.abs(near_certain_fracs - np.median(near_certain_fracs)))
    )
    std_means = float(np.std(rollout_means, ddof=0))

    return {
        "r_neg_max_median_gap": -max_median_gap,
        "r_neg_near_certain_mad": -mad_near_certain,
        "r_neg_rollout_mean_std": -std_means,
    }


AxisExtractor = Callable[[PromptAuditRecord, Optional[SCARConfig]], Dict[str, float]]

CORE_AXIS_EXTRACTORS: Dict[str, AxisExtractor] = {
    "S": extract_axis_s,
    "C": extract_axis_c,
    "A": extract_axis_a,
    "R": extract_axis_r,
}


def extract_scar_signatures(
    record: PromptAuditRecord,
    axes: Sequence[str] = ("S", "C", "A", "R"),
    config: Optional[SCARConfig] = None,
    extra_extractors: Optional[Mapping[str, AxisExtractor]] = None,
) -> Dict[str, float]:
    """Extract all requested SCAR (and optional extension) signatures for one prompt."""
    cfg = config or SCARConfig()
    extractors: Dict[str, AxisExtractor] = dict(CORE_AXIS_EXTRACTORS)
    if extra_extractors:
        extractors.update(extra_extractors)

    features: Dict[str, float] = {}
    for axis in axes:
        if axis not in extractors:
            raise KeyError(f"Unknown SCAR axis: {axis!r}")
        features.update(extractors[axis](record, cfg))
    return features


def _safe_corr(x: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 3:
        return 0.0
    xv = x[mask]
    yv = y[mask]
    sx = float(np.std(xv))
    sy = float(np.std(yv))
    if sx < eps or sy < eps:
        return 0.0
    r = float(np.corrcoef(xv, yv)[0, 1])
    return r if math.isfinite(r) else 0.0


def _otsu_mixture_excess(u: np.ndarray, eps: float = 1e-8) -> float:
    """Label-free 1D Otsu between-class variance excess over a unimodal Gaussian (2/pi).

    For unimodal standard normal noise, max between-class variance ratio is 2/pi (~0.6366),
    yielding 0.0. For a cleanly separated seen/unseen mixture on an axis, eta^2 approaches
    0.75-0.95, yielding a strong positive precision signal without any labels.
    """
    vals = u[np.isfinite(u)]
    n = vals.size
    if n < 6:
        return 0.0
    var_total = float(np.var(vals, ddof=0))
    if var_total < eps:
        return 0.0

    xs = np.sort(vals)
    csum = np.cumsum(xs)
    total = float(csum[-1])

    # Evaluate every valid 2-way split k in [1, n-1] that separates distinct values.
    counts_left = np.arange(1, n, dtype=np.float64)
    counts_right = float(n) - counts_left
    sum_left = csum[:-1]
    sum_right = total - sum_left

    mu_left = sum_left / counts_left
    mu_right = sum_right / counts_right
    w_left = counts_left / float(n)
    w_right = counts_right / float(n)

    between_var = w_left * w_right * (mu_left - mu_right) ** 2
    min_side = max(1, int(0.10 * n))
    valid = (xs[:-1] < xs[1:]) & (counts_left >= min_side) & (counts_right >= min_side)
    if not np.any(valid):
        return 0.0

    eta2 = float(np.max(between_var[valid])) / var_total
    gaussian_ref = 2.0 / math.pi
    if eta2 <= gaussian_ref:
        return 0.0
    return float(min(1.0, (eta2 - gaussian_ref) / (1.0 - gaussian_ref)))


@dataclass
class SCARCalibrationResult:
    """Outputs of label-free SCAR-Cal scoring on a cohort."""

    scores: np.ndarray
    axis_scores: Dict[str, np.ndarray]
    axis_weights: Dict[str, float]
    axis_coherence: Dict[str, float]
    axis_consensus: Dict[str, float]
    feature_matrix: Dict[str, np.ndarray]
    active_axes: Tuple[str, ...]


class SCARCalibrator:
    """Label-free SCAR-Cal balanced z-score axis calibrator and scorer.

    Supports full SCAR (S+C+A+R), pure black-box mode (C+A), and extensible
    custom axes (such as Axis G from `structural_axis.py`). Never uses
    ground-truth membership labels during calibration or scoring.
    """

    def __init__(
        self,
        axes: Sequence[str] = ("S", "C", "A", "R"),
        mode: Optional[str] = None,
        weighting: str = "consensus_precision",
        config: Optional[SCARConfig] = None,
        extra_axis_specs: Optional[Mapping[str, Tuple[Sequence[str], AxisExtractor]]] = None,
    ) -> None:
        if weighting not in ("consensus_precision", "equal"):
            raise ValueError(f"Unsupported weighting mode: {weighting!r}")

        self.config = config or SCARConfig()
        self.weighting = weighting

        self._axis_features: Dict[str, Tuple[str, ...]] = dict(CORE_AXIS_FEATURES)
        self._axis_extractors: Dict[str, AxisExtractor] = dict(CORE_AXIS_EXTRACTORS)
        if extra_axis_specs:
            for axis_name, (feat_names, extractor) in extra_axis_specs.items():
                self._axis_features[axis_name] = tuple(feat_names)
                self._axis_extractors[axis_name] = extractor

        if mode is not None:
            mode_norm = mode.lower().strip()
            if mode_norm == "full":
                axes = ("S", "C", "A", "R")
            elif mode_norm in ("blackbox", "black_box", "bb"):
                axes = ("C", "A")
            elif mode_norm in ("full+g", "scar+g"):
                axes = ("S", "C", "A", "R", "G")
            elif mode_norm in ("blackbox+g", "black_box+g", "bb+g"):
                axes = ("C", "A", "G")
            else:
                raise ValueError(f"Unknown mode: {mode!r}")

        for ax in axes:
            if ax not in self._axis_extractors:
                raise KeyError(
                    f"Axis {ax!r} is not registered. Provide it via extra_axis_specs."
                )

        self.axes: Tuple[str, ...] = tuple(axes)
        self.feature_means_: Dict[str, float] = {}
        self.feature_stds_: Dict[str, float] = {}
        self.axis_means_: Dict[str, float] = {}
        self.axis_stds_: Dict[str, float] = {}
        self.active_features_: Dict[str, Tuple[str, ...]] = {}
        self.active_axes_: Tuple[str, ...] = ()
        self.axis_coherence_: Dict[str, float] = {}
        self.axis_consensus_: Dict[str, float] = {}
        self.axis_separation_: Dict[str, float] = {}
        self.axis_weights_: Dict[str, float] = {}
        self._is_fitted: bool = False

    def _extract_cohort_features(
        self, records: Sequence[PromptAuditRecord]
    ) -> Dict[str, np.ndarray]:
        n = len(records)
        feat_cols: Dict[str, np.ndarray] = {}
        for ax in self.axes:
            for fname in self._axis_features[ax]:
                feat_cols[fname] = np.full(n, np.nan, dtype=np.float64)

        for i, rec in enumerate(records):
            feats = extract_scar_signatures(
                rec,
                axes=self.axes,
                config=self.config,
                extra_extractors=self._axis_extractors,
            )
            for fname, val in feats.items():
                if fname in feat_cols:
                    feat_cols[fname][i] = float(val)
        return feat_cols

    def fit(
        self,
        records: Sequence[PromptAuditRecord],
        precomputed_features: Optional[Mapping[str, np.ndarray]] = None,
    ) -> "SCARCalibrator":
        """Calibrate z-score statistics and label-free axis weights on an unlabeled cohort."""
        if len(records) == 0:
            raise ValueError("Cannot fit SCARCalibrator on an empty cohort.")

        eps = self.config.eps
        if precomputed_features is not None:
            feat_cols = {
                fname: np.asarray(precomputed_features[fname], dtype=np.float64)
                for ax in self.axes
                for fname in self._axis_features[ax]
            }
        else:
            feat_cols = self._extract_cohort_features(records)
        n = len(records)

        self.feature_means_.clear()
        self.feature_stds_.clear()
        self.axis_means_.clear()
        self.axis_stds_.clear()
        self.active_features_.clear()
        self.axis_coherence_.clear()
        self.axis_consensus_.clear()
        self.axis_separation_.clear()
        self.axis_weights_.clear()

        z_features: Dict[str, np.ndarray] = {}
        raw_axis_scores: Dict[str, np.ndarray] = {}
        std_axis_scores: Dict[str, np.ndarray] = {}
        active_axes: List[str] = []

        for ax in self.axes:
            ax_active_feats: List[str] = []
            for fname in self._axis_features[ax]:
                col = feat_cols[fname]
                finite = col[np.isfinite(col)]
                if finite.size == 0:
                    self.feature_means_[fname] = 0.0
                    self.feature_stds_[fname] = 0.0
                    z_features[fname] = np.zeros(n, dtype=np.float64)
                    continue
                mu = float(np.mean(finite))
                sd = float(np.std(finite, ddof=0))
                self.feature_means_[fname] = mu
                self.feature_stds_[fname] = sd
                if sd < eps:
                    z_features[fname] = np.zeros(n, dtype=np.float64)
                else:
                    z = (col - mu) / sd
                    z = np.where(np.isfinite(z), z, 0.0)
                    z_features[fname] = z
                    ax_active_feats.append(fname)

            self.active_features_[ax] = tuple(ax_active_feats)
            if not ax_active_feats:
                self.axis_means_[ax] = 0.0
                self.axis_stds_[ax] = 0.0
                self.axis_coherence_[ax] = 0.0
                continue

            # Balanced axis score: equal-weighted mean of standardized features in this axis.
            stacked = np.vstack([z_features[f] for f in ax_active_feats])
            raw_u = np.mean(stacked, axis=0)
            u_mu = float(np.mean(raw_u))
            u_sd = float(np.std(raw_u, ddof=0))
            self.axis_means_[ax] = u_mu
            self.axis_stds_[ax] = u_sd
            raw_axis_scores[ax] = raw_u

            if u_sd < eps:
                self.axis_coherence_[ax] = 0.0
                continue

            std_axis_scores[ax] = (raw_u - u_mu) / u_sd
            active_axes.append(ax)

            # Label-free within-axis coherence (mean positive pairwise correlation among features).
            m = len(ax_active_feats)
            if m == 1:
                self.axis_coherence_[ax] = 0.5
            else:
                pair_corrs: List[float] = []
                for i in range(m):
                    for j in range(i + 1, m):
                        c = _safe_corr(
                            z_features[ax_active_feats[i]],
                            z_features[ax_active_feats[j]],
                            eps=eps,
                        )
                        pair_corrs.append(max(0.0, c))
                self.axis_coherence_[ax] = float(np.mean(pair_corrs)) if pair_corrs else 0.0

        self.active_axes_ = tuple(active_axes)

        if not active_axes:
            for ax in self.axes:
                self.axis_consensus_[ax] = 0.0
                self.axis_weights_[ax] = 0.0
            self._is_fitted = True
            return self

        # Label-free cross-axis consensus and 1D Otsu mixture separation per active axis.
        for ax in self.axes:
            if ax not in std_axis_scores:
                self.axis_consensus_[ax] = 0.0
                self.axis_separation_[ax] = 0.0
                continue
            self.axis_separation_[ax] = _otsu_mixture_excess(std_axis_scores[ax], eps=eps)
            if len(active_axes) == 1:
                self.axis_consensus_[ax] = 1.0
            else:
                others = [
                    max(0.0, _safe_corr(std_axis_scores[ax], std_axis_scores[other], eps=eps))
                    for other in active_axes
                    if other != ax
                ]
                self.axis_consensus_[ax] = float(np.mean(others)) if others else 0.0

        # Compute axis weights (either equal or consensus+precision weighting).
        if self.weighting == "equal":
            w_val = 1.0 / float(len(active_axes))
            for ax in self.axes:
                self.axis_weights_[ax] = w_val if ax in std_axis_scores else 0.0
        else:
            raw_weights: Dict[str, float] = {}
            for ax in active_axes:
                coh = self.axis_coherence_.get(ax, 0.0)
                con = self.axis_consensus_.get(ax, 0.0)
                sep = self.axis_separation_.get(ax, 0.0)
                # Label-free consensus + mixture precision weighting:
                # - Cross-axis consensus rewards axes aligned with the shared cohort factor.
                # - Otsu mixture separation (excess over unimodal Gaussian 2/pi) detects
                #   bimodal seen/unseen collapse even when surface axes are confounded or
                #   degraded under heavy rewrites.
                # - Within-axis coherence acts as a gentle reliability multiplier (avoiding
                #   spurious blow-up from collinear feature summaries).
                consensus_term = con * (0.5 + 0.5 * coh)
                precision_term = (sep / max(0.08, 1.0 - min(sep, self.config.max_signal_cap)))
                raw_weights[ax] = self.config.weight_floor + consensus_term + 1.5 * precision_term
            total_w = float(sum(raw_weights.values()))
            for ax in self.axes:
                if ax in raw_weights and total_w > 0.0:
                    self.axis_weights_[ax] = raw_weights[ax] / total_w
                else:
                    self.axis_weights_[ax] = 0.0

        self._is_fitted = True
        return self

    def transform(
        self,
        records: Sequence[PromptAuditRecord],
        precomputed_features: Optional[Mapping[str, np.ndarray]] = None,
    ) -> SCARCalibrationResult:
        """Score a cohort using previously calibrated parameters."""
        if not self._is_fitted:
            raise RuntimeError("SCARCalibrator must be fitted before calling transform/score.")

        eps = self.config.eps
        if precomputed_features is not None:
            feat_cols = {
                fname: np.asarray(precomputed_features[fname], dtype=np.float64)
                for ax in self.axes
                for fname in self._axis_features[ax]
            }
        else:
            feat_cols = self._extract_cohort_features(records)
        n = len(records)

        axis_scores: Dict[str, np.ndarray] = {}
        final_scores = np.zeros(n, dtype=np.float64)

        for ax in self.axes:
            ax_feats = self.active_features_.get(ax, ())
            u_sd = self.axis_stds_.get(ax, 0.0)
            if not ax_feats or u_sd < eps:
                axis_scores[ax] = np.zeros(n, dtype=np.float64)
                continue

            z_list: List[np.ndarray] = []
            for fname in ax_feats:
                col = feat_cols[fname]
                mu = self.feature_means_[fname]
                sd = self.feature_stds_[fname]
                z = (col - mu) / sd
                z = np.where(np.isfinite(z), z, 0.0)
                z_list.append(z)

            raw_u = np.mean(np.vstack(z_list), axis=0)
            u_std = (raw_u - self.axis_means_[ax]) / u_sd
            axis_scores[ax] = u_std
            final_scores += self.axis_weights_.get(ax, 0.0) * u_std

        return SCARCalibrationResult(
            scores=final_scores,
            axis_scores=axis_scores,
            axis_weights=dict(self.axis_weights_),
            axis_coherence=dict(self.axis_coherence_),
            axis_consensus=dict(self.axis_consensus_),
            feature_matrix=feat_cols,
            active_axes=self.active_axes_,
        )

    def score(self, records: Sequence[PromptAuditRecord]) -> np.ndarray:
        """Return 1D array of calibrated SCAR membership scores."""
        return self.transform(records).scores

    def fit_transform(
        self,
        records: Sequence[PromptAuditRecord],
        precomputed_features: Optional[Mapping[str, np.ndarray]] = None,
    ) -> SCARCalibrationResult:
        """Fit on unlabeled cohort and return full SCARCalibrationResult (single extraction)."""
        if precomputed_features is not None:
            feat_cols = precomputed_features
        else:
            feat_cols = self._extract_cohort_features(records)
        self.fit(records, precomputed_features=feat_cols)
        return self.transform(records, precomputed_features=feat_cols)

    def fit_score(
        self,
        records: Sequence[PromptAuditRecord],
        precomputed_features: Optional[Mapping[str, np.ndarray]] = None,
    ) -> np.ndarray:
        """Fit on unlabeled cohort and return 1D array of SCAR membership scores."""
        return self.fit_transform(records, precomputed_features=precomputed_features).scores


def score_scar_cal(
    records: Sequence[PromptAuditRecord],
    mode: str = "full",
    weighting: str = "consensus_precision",
    config: Optional[SCARConfig] = None,
    extra_axis_specs: Optional[Mapping[str, Tuple[Sequence[str], AxisExtractor]]] = None,
) -> SCARCalibrationResult:
    """Convenience function for one-shot label-free SCAR-Cal auditing."""
    cal = SCARCalibrator(
        mode=mode,
        weighting=weighting,
        config=config,
        extra_axis_specs=extra_axis_specs,
    )
    return cal.fit_transform(records)


def roc_curve(
    y_true: Sequence[int], y_score: Sequence[float]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure NumPy ROC curve (fpr, tpr, thresholds) handling score ties exactly."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.size != s.size:
        raise ValueError("y_true and y_score must be 1D sequences of identical length.")
    if y.size == 0:
        raise ValueError("Empty input arrays.")

    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        raise ValueError("Both positive (1) and negative (0) labels are required for ROC.")

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Group tied scores so each threshold corresponds to a distinct score value.
    distinct_indices = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_indices, y_sorted.size - 1]

    tps = np.cumsum(y_sorted == 1)[threshold_idxs].astype(np.float64)
    fps = np.cumsum(y_sorted == 0)[threshold_idxs].astype(np.float64)
    thresholds = s_sorted[threshold_idxs]

    tpr = np.r_[0.0, tps / float(pos)]
    fpr = np.r_[0.0, fps / float(neg)]
    thresholds = np.r_[np.inf, thresholds]
    return fpr, tpr, thresholds


def roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Exact rank-based ROC-AUC (Mann-Whitney U) with tie averaging via SciPy."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    if y.ndim != 1 or s.ndim != 1 or y.size != s.size:
        raise ValueError("y_true and y_score must be 1D sequences of identical length.")

    pos_mask = y == 1
    neg_mask = y == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both positive (1) and negative (0) labels are required for ROC-AUC.")
    if n_pos + n_neg != y.size:
        raise ValueError("y_true must contain only binary values 0 and 1.")

    ranks = rankdata(s, method="average")
    sum_pos_ranks = float(np.sum(ranks[pos_mask]))
    auc = (sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(auc)


def tpr_at_fpr(
    y_true: Sequence[int], y_score: Sequence[float], target_fpr: float = 0.05
) -> float:
    """Evaluate TPR at a target FPR (default 5%) on the exact ROC curve."""
    if not (0.0 <= target_fpr <= 1.0):
        raise ValueError("target_fpr must be in [0, 1].")
    fpr, tpr, _ = roc_curve(y_true, y_score)

    # Collapse vertical jumps at identical FPR values by retaining the maximum TPR
    # achievable at each distinct FPR, then interpolate cleanly across tie diagonals.
    uniq_fpr, inv = np.unique(fpr, return_inverse=True)
    max_tpr = np.zeros_like(uniq_fpr)
    for idx, grp in enumerate(inv):
        if tpr[idx] > max_tpr[grp]:
            max_tpr[grp] = tpr[idx]

    return float(np.interp(target_fpr, uniq_fpr, max_tpr))
