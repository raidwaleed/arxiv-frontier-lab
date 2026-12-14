from __future__ import annotations

import math
import re
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .scar import (
    AxisExtractor,
    PromptAuditRecord,
    SCARCalibrator,
    SCARConfig,
    aligned_token_entropy,
    normalized_token_edit_distance,
    pairwise_distance_matrix,
)

AXIS_G_FEATURES: Tuple[str, ...] = (
    "g_mean_struct_sim",
    "g_closest_pair_struct_sim",
    "g_medoid_struct_ball_frac",
    "g_neg_skeleton_entropy",
)

# Clause boundary splitter (newlines, semicolons, sentence-ending periods not inside decimals).
_CLAUSE_SPLIT_RE = re.compile(r"(?:\r?\n|;|(?<!\d)\.(?!\d))+")

# Normalization of Unicode math symbols to canonical ASCII operators.
_UNICODE_OP_MAP = str.maketrans(
    {
        "\u00d7": "*",  # multiplication sign
        "\u00b7": "*",  # middle dot
        "\u22c5": "*",  # dot operator
        "\u00f7": "/",  # division sign
        "\u2212": "-",  # unicode minus
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2264": "<=",
        "\u2265": ">=",
        "\u2260": "!=",
    }
)

# Tokenizer for symbolic math & reasoning cues within a clause.
_EXPR_TOKEN_RE = re.compile(
    r"""
    (?P<IMPLICIT_MUL>\d+(?:,\d{3})*(?:\.\d+)?[a-zA-Z](?![a-zA-Z]))
    | (?P<NUM>\$?\d+(?:,\d{3})*(?:\.\d+)?%?)
    | (?P<OP>\*\*|<=|>=|!=|==|[+\-*/^=<>()])
    | (?P<WORD>[a-zA-Z]+)
    """,
    re.VERBOSE,
)

_MATH_FUNCS = frozenset(
    {"sqrt", "log", "ln", "abs", "sin", "cos", "tan", "frac", "gcd", "lcm", "mod", "floor", "ceil"}
)

_VERBAL_OP_MAP: Dict[str, str] = {
    "plus": "+",
    "add": "+",
    "added": "+",
    "adding": "+",
    "sum": "+",
    "minus": "-",
    "subtract": "-",
    "subtracted": "-",
    "subtracting": "-",
    "difference": "-",
    "times": "*",
    "multiply": "*",
    "multiplied": "*",
    "multiplying": "*",
    "product": "*",
    "divided": "/",
    "divide": "/",
    "dividing": "/",
    "quotient": "/",
    "equals": "=",
    "equal": "=",
    "squared": "^2",
    "cubed": "^3",
}

_DISCOURSE_FALLBACK_MAP: Dict[str, str] = {
    "if": "LOGIC_IF",
    "then": "LOGIC_THEN",
    "because": "LOGIC_BECAUSE",
    "since": "LOGIC_BECAUSE",
    "therefore": "LOGIC_THEREFORE",
    "thus": "LOGIC_THEREFORE",
    "hence": "LOGIC_THEREFORE",
    "assume": "LOGIC_ASSUME",
    "suppose": "LOGIC_ASSUME",
    "contradiction": "LOGIC_CONTRA",
    "implies": "LOGIC_IMPLIES",
    "check": "LOGIC_CHECK",
    "verify": "LOGIC_CHECK",
}

# Single-letter English words unlikely to be standalone variables unless next to math ops.
_COMMON_SINGLE_WORDS = frozenset({"a", "i"})

_EXPLICIT_OPS = frozenset({"+", "-", "*", "/", "^", "=", "<", ">", "<=", ">=", "!="})


def _canonical_number_key(raw_num: str) -> Tuple[str, bool]:
    """Normalize a numeric literal to a canonical hashable key and percent flag."""
    s = raw_num.strip()
    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1]
    if s.startswith("$"):
        s = s[1:]
    s = s.replace(",", "")
    try:
        val = float(s)
        if math.isfinite(val):
            if abs(val - round(val)) < 1e-9:
                return str(int(round(val))), is_pct
            return f"{val:.8g}", is_pct
    except ValueError:
        pass
    return s, is_pct


def _is_math_op_token(kind: str, val: str) -> bool:
    if kind == "OP":
        return val in _EXPLICIT_OPS or val in ("(", ")", "**", "==")
    return kind == "WORD" and val.lower() in _MATH_FUNCS


def extract_skeleton(
    text: str,
    final_answer: Optional[str] = None,
) -> List[str]:
    """Extract a canonicalized symbolic/structural reasoning skeleton from a rollout.

    Concrete numeric literals are mapped in order of first appearance to
    `NUM_0, NUM_1, ...`, algebraic variables to `VAR_0, VAR_1, ...`, and
    mathematical operators/equations/step boundaries are preserved while
    stripping cover-story vocabulary and surface prose phrasing.
    """
    if not text or not text.strip():
        return []

    cleaned = text.translate(_UNICODE_OP_MAP)
    cleaned = cleaned.replace("->", "=").replace("=>", "=")
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(cleaned) if c.strip()]

    num_map: Dict[str, str] = {}
    var_map: Dict[str, str] = {}

    def get_num_token(raw_num: str) -> List[str]:
        key, is_pct = _canonical_number_key(raw_num)
        if key not in num_map:
            num_map[key] = f"NUM_{len(num_map)}"
        tok = num_map[key]
        return [tok, "PCT"] if is_pct else [tok]

    def get_var_token(var_name: str) -> str:
        key = var_name.lower()
        if key not in var_map:
            var_map[key] = f"VAR_{len(var_map)}"
        return var_map[key]

    skeleton: List[str] = []

    for clause in clauses:
        raw_tokens: List[Tuple[str, str]] = []
        for match in _EXPR_TOKEN_RE.finditer(clause):
            kind = match.lastgroup or ""
            val = match.group()
            raw_tokens.append((kind, val))

        if not raw_tokens:
            continue

        # Detect whether this clause contains explicit symbolic math structure.
        has_explicit_op = any(
            kind == "OP" and val in _EXPLICIT_OPS for kind, val in raw_tokens
        ) or any(kind == "IMPLICIT_MUL" for kind, _ in raw_tokens)
        has_num = any(kind in ("NUM", "IMPLICIT_MUL") for kind, _ in raw_tokens)

        clause_skel: List[str] = []

        if has_explicit_op:
            # Extract clean symbolic expression tokens, ignoring surrounding prose words.
            for idx, (kind, val) in enumerate(raw_tokens):
                if kind == "IMPLICIT_MUL":
                    num_part = val[:-1]
                    var_part = val[-1]
                    clause_skel.extend(get_num_token(num_part))
                    clause_skel.append("*")
                    clause_skel.append(get_var_token(var_part))
                elif kind == "NUM":
                    clause_skel.extend(get_num_token(val))
                elif kind == "OP":
                    if val == "**":
                        clause_skel.append("^")
                    elif val == "==":
                        clause_skel.append("=")
                    else:
                        clause_skel.append(val)
                elif kind == "WORD":
                    low = val.lower()
                    if low in _MATH_FUNCS:
                        clause_skel.append(f"FN_{low.upper()}")
                    elif len(low) == 1 and low.isalpha():
                        # Treat single letter as algebraic variable if adjacent to an operator
                        # or number (or not 'a'/'i' preceded by let/for/solve/find/variable).
                        prev_tok = raw_tokens[idx - 1] if idx > 0 else ("", "")
                        next_tok = raw_tokens[idx + 1] if idx + 1 < len(raw_tokens) else ("", "")
                        near_math = (
                            _is_math_op_token(*prev_tok)
                            or _is_math_op_token(*next_tok)
                            or prev_tok[0] in ("NUM", "IMPLICIT_MUL")
                            or next_tok[0] in ("NUM", "IMPLICIT_MUL")
                            or (
                                prev_tok[0] == "WORD"
                                and prev_tok[1].lower()
                                in ("let", "for", "variable", "unknown", "where", "find", "solve")
                            )
                        )
                        if near_math and (
                            low not in _COMMON_SINGLE_WORDS
                            or _is_math_op_token(*prev_tok)
                            or _is_math_op_token(*next_tok)
                        ):
                            clause_skel.append(get_var_token(low))
        elif has_num:
            # No explicit ASCII operators in this clause: capture numbers + verbal math ops
            # ONLY if at least one verbal operator is present (avoids capturing noisy prose numbers).
            verbal_ops_present = any(
                kind == "WORD" and val.lower() in _VERBAL_OP_MAP for kind, val in raw_tokens
            )
            if verbal_ops_present:
                for kind, val in raw_tokens:
                    if kind == "NUM":
                        clause_skel.extend(get_num_token(val))
                    elif kind == "WORD":
                        low = val.lower()
                        if low in _VERBAL_OP_MAP:
                            op = _VERBAL_OP_MAP[low]
                            if op == "^2":
                                clause_skel.extend(["^", "CONST_2"])
                            elif op == "^3":
                                clause_skel.extend(["^", "CONST_3"])
                            else:
                                clause_skel.append(op)
                        elif low in _MATH_FUNCS:
                            clause_skel.append(f"FN_{low.upper()}")

        if clause_skel:
            if skeleton:
                skeleton.append("STEP")
            skeleton.extend(clause_skel)

    # Discourse-logic fallback for purely non-numeric reasoning rollouts.
    if not skeleton:
        for match in _EXPR_TOKEN_RE.finditer(cleaned):
            if match.lastgroup == "WORD":
                low = match.group().lower()
                if low in _DISCOURSE_FALLBACK_MAP:
                    skeleton.append(_DISCOURSE_FALLBACK_MAP[low])

    # Bind final answer slot to the derivation's canonical number space if numeric.
    if final_answer is not None and str(final_answer).strip():
        ans_str = str(final_answer).strip()
        if re.fullmatch(r"\$?-?\d+(?:,\d{3})*(?:\.\d+)?%?", ans_str):
            neg = ans_str.startswith("-")
            raw_abs = ans_str[1:] if neg else ans_str
            if skeleton:
                skeleton.append("STEP")
            skeleton.append("FINAL")
            skeleton.append("=")
            if neg:
                skeleton.append("-")
            skeleton.extend(get_num_token(raw_abs))

    return skeleton


def format_skeleton(tokens: Sequence[str]) -> str:
    """Human-readable representation of a canonicalized skeleton token sequence."""
    return " ".join(tokens)


def structural_distance(skel_a: Sequence[str], skel_b: Sequence[str]) -> float:
    """Normalized edit distance in [0, 1] between two canonicalized skeletons."""
    return normalized_token_edit_distance(skel_a, skel_b)


def structural_similarity(skel_a: Sequence[str], skel_b: Sequence[str]) -> float:
    """Structural similarity in [0, 1] between two canonicalized skeletons."""
    return 1.0 - structural_distance(skel_a, skel_b)


def extract_axis_g(
    record: PromptAuditRecord,
    config: Optional[SCARConfig] = None,
    tau_struct: float = 0.25,
) -> Dict[str, float]:
    """Axis G (Structural / Symbolic Skeleton Collapse, 4 signatures).

    Computes cross-rollout structural similarity, medoid concentration, and
    aligned skeleton entropy over canonicalized math/reasoning skeletons.
    All signatures are oriented so higher = stronger structural collapse (RL scar).
    """
    _ = config
    rollouts = record.rollouts
    k = len(rollouts)
    if k < 2:
        return {name: float("nan") for name in AXIS_G_FEATURES}

    skeletons = [extract_skeleton(r.text, final_answer=r.final_answer) for r in rollouts]
    if all(len(s) == 0 for s in skeletons):
        return {name: float("nan") for name in AXIS_G_FEATURES}

    dist_mat = pairwise_distance_matrix(skeletons, dist_fn=structural_distance)
    triu_i, triu_j = np.triu_indices(k, k=1)
    pair_dists = dist_mat[triu_i, triu_j]

    mean_struct_sim = 1.0 - float(np.mean(pair_dists))
    closest_pair_struct_sim = 1.0 - float(np.min(pair_dists))

    medoid_idx = int(np.argmin(dist_mat.sum(axis=1)))
    medoid_ball_frac = float(np.mean(dist_mat[medoid_idx] <= tau_struct))

    skel_entropy = aligned_token_entropy(skeletons, medoid_idx=medoid_idx)

    return {
        "g_mean_struct_sim": mean_struct_sim,
        "g_closest_pair_struct_sim": closest_pair_struct_sim,
        "g_medoid_struct_ball_frac": medoid_ball_frac,
        "g_neg_skeleton_entropy": -skel_entropy,
    }


def make_axis_g_extractor(tau_struct: float = 0.25) -> AxisExtractor:
    """Create a SCARConfig-compatible Axis G extractor bound to `tau_struct`."""

    def _extractor(
        record: PromptAuditRecord, config: Optional[SCARConfig] = None
    ) -> Dict[str, float]:
        return extract_axis_g(record, config=config, tau_struct=tau_struct)

    return _extractor


def axis_g_spec(tau_struct: float = 0.25) -> Dict[str, Tuple[Sequence[str], AxisExtractor]]:
    """Return `extra_axis_specs` mapping registering Axis G for `SCARCalibrator`."""
    return {"G": (AXIS_G_FEATURES, make_axis_g_extractor(tau_struct=tau_struct))}


def build_scar_plus_g_calibrator(
    mode: str = "full+g",
    weighting: str = "consensus_precision",
    config: Optional[SCARConfig] = None,
    tau_struct: float = 0.25,
) -> SCARCalibrator:
    """Build a `SCARCalibrator` equipped with Axis G (`full+g` or `blackbox+g`)."""
    return SCARCalibrator(
        mode=mode,
        weighting=weighting,
        config=config,
        extra_axis_specs=axis_g_spec(tau_struct=tau_struct),
    )
