from __future__ import annotations

"""Exact Two-Stage Size-Precision Admissibility Criterion for Quantum Linear Solvers.

Implements the framework of arXiv:2612.18831 ("A Size-precision Admissibility
Criterion for Quantum Advantage in Quantum Linear Solvers"):

- Eq. (7): Readout lower bounds (incoherent sampling vs. coherent amplitude estimation),
  with effective dimension ``D_eff <= D`` and deliverable branch rule
  (``functional -> g_R = 0``, ``full_vector -> g_R = 1``).
- Eq. (8): Stage 1 Exponent Gate ``g_R + g_kappa + g_G < g_cl`` with the
  non-QRAM circuit data-loading floor ``g_G >= 0.5`` (vs. ``g_G = 0`` for
  closed-form arithmetic stencils).
- Eq. (9): Stage 2 Constant-Factor Test & Break-Even Price ``r* = C_cl(n) / G_tot(n)``
  and crossover size scaling ``n* ~ eps^(-p / (g_cl - g_R - g_kappa - g_G))``,
  evaluated against the three hardware reference bands:
  - ``R_IDEAL = 1.0`` (error-correction-free floor; ``r* < 1`` is impossible at any price),
  - ``R_WORK = 1.4e8`` (physical qubit-cycles per logical Toffoli),
  - ``R_TIME = 3.4e13`` (exascale classical ops per logical Toffoli).
"""

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Paper Hardware Reference Bands (Eq. 9)
# ---------------------------------------------------------------------------
R_IDEAL: float = 1.0
R_WORK: float = 1.4e8
R_TIME: float = 3.4e13

HARDWARE_BANDS: Dict[str, float] = {
    "r_ideal": R_IDEAL,
    "r_work": R_WORK,
    "r_time": R_TIME,
}

# Stage 1 exponent-margin threshold separating MARGINAL from clean PASS
DEFAULT_MARGINAL_MARGIN: float = 0.15

# Non-QRAM circuit data-loading lower bound on gate-cost exponent g_G
CIRCUIT_NO_QRAM_G_FLOOR: float = 0.5

VALID_DELIVERABLES: Tuple[str, ...] = ("functional", "full_vector")
VALID_DATA_LOADING: Tuple[str, ...] = (
    "arithmetic_stencil",
    "circuit_no_qram",
    "qram_assumed",
    "custom",
)
VALID_READOUT_MODES: Tuple[str, ...] = ("coherent", "sampling", "auto")
VALID_CLAIMED_SPEEDUPS: Tuple[str, ...] = ("polynomial", "exponential")

# Safe float64 upper bound for 10**x serialization without OverflowError
_MAX_SAFE_LOG10: float = 300.0


def deliverable_readout_exponent(deliverable: str) -> float:
    """Return the readout exponent ``g_R`` from the deliverable branch rule (Eq. 7).

    - ``"functional"`` (scalar or O(1) observable) -> ``g_R = 0.0``
    - ``"full_vector"`` (all N solution entries) -> ``g_R = 1.0``
    """
    norm = deliverable.strip().lower()
    if norm == "functional":
        return 0.0
    if norm == "full_vector":
        return 1.0
    raise ValueError(
        f"Invalid deliverable {deliverable!r}; expected one of {VALID_DELIVERABLES}."
    )


def effective_gate_exponent(g_G: float, data_loading: str = "custom") -> Tuple[float, bool]:
    """Resolve effective ``g_G`` respecting the data-loading architectural constraint.

    - ``"circuit_no_qram"`` enforces the ``g_G >= 0.5`` circuit-loading lower bound.
    - ``"arithmetic_stencil"`` permits ``g_G = 0.0`` (explicit closed-form / sparse oracle).
    - ``"qram_assumed"`` or ``"custom"`` accepts any ``g_G >= 0.0``.

    Returns ``(effective_g_G, floor_applied)``.
    """
    if g_G < 0.0 or not math.isfinite(g_G):
        raise ValueError(f"g_G must be a finite non-negative float, got {g_G!r}.")
    mode = data_loading.strip().lower()
    if mode not in VALID_DATA_LOADING:
        raise ValueError(
            f"Invalid data_loading {data_loading!r}; expected one of {VALID_DATA_LOADING}."
        )
    if mode == "circuit_no_qram" and g_G < CIRCUIT_NO_QRAM_G_FLOOR:
        return CIRCUIT_NO_QRAM_G_FLOOR, True
    return float(g_G), False


@dataclass(frozen=True)
class ReadoutBounds:
    """Eq. (7) readout repetition floors for incoherent sampling vs. coherent readout."""

    deliverable: str
    g_R: float
    D: float
    D_eff: float
    p_succ: float
    f: float
    eps: float
    sampling_floor: float
    coherent_floor: float
    best_floor: float
    best_mode: str
    coherent_advantage_eps_threshold: float
    sampling_precision_exponent: float = 2.0
    coherent_precision_exponent: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_readout_bounds(
    deliverable: str,
    D: float,
    D_eff: float,
    p_succ: float,
    f: float,
    eps: float,
) -> ReadoutBounds:
    """Evaluate Eq. (7) sampling and coherent readout lower bounds.

    Formulas (Eq. 7):
        sampling_floor = D_eff / (p_succ * f * eps^2)
        coherent_floor = sqrt(D * D_eff / (p_succ * f)) / eps

    Constraints:
        - ``D >= 1`` (finite)
        - ``0 < D_eff <= D``
        - ``0 < p_succ <= 1``
        - ``0 < f <= 1``
        - ``0 < eps < 1`` (or any finite ``eps > 0``)
    """
    g_R = deliverable_readout_exponent(deliverable)
    norm_deliv = deliverable.strip().lower()

    if not math.isfinite(D) or D < 1.0:
        raise ValueError(f"D must be finite and >= 1, got {D!r}.")
    if not math.isfinite(D_eff) or D_eff <= 0.0:
        raise ValueError(f"D_eff must be finite and > 0, got {D_eff!r}.")
    if D_eff > D * (1.0 + 1e-12):
        raise ValueError(f"D_eff ({D_eff}) must satisfy D_eff <= D ({D}).")
    # Clamp tiny floating-point rounding overshoot
    d_eff_clean = min(float(D_eff), float(D))

    if not math.isfinite(p_succ) or not (0.0 < p_succ <= 1.0):
        raise ValueError(f"p_succ must lie in (0, 1], got {p_succ!r}.")
    if not math.isfinite(f) or not (0.0 < f <= 1.0):
        raise ValueError(f"f must lie in (0, 1], got {f!r}.")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}.")

    denom_pf = float(p_succ) * float(f)
    sampling_floor = d_eff_clean / (denom_pf * (float(eps) ** 2))
    coherent_floor = math.sqrt((float(D) * d_eff_clean) / denom_pf) / float(eps)

    if coherent_floor <= sampling_floor:
        best_floor = coherent_floor
        best_mode = "coherent"
    else:
        best_floor = sampling_floor
        best_mode = "sampling"

    # Coherent beats sampling iff eps < sqrt(D_eff / (D * p_succ * f))
    coherent_thresh = math.sqrt(d_eff_clean / (float(D) * denom_pf))

    return ReadoutBounds(
        deliverable=norm_deliv,
        g_R=g_R,
        D=float(D),
        D_eff=d_eff_clean,
        p_succ=float(p_succ),
        f=float(f),
        eps=float(eps),
        sampling_floor=sampling_floor,
        coherent_floor=coherent_floor,
        best_floor=best_floor,
        best_mode=best_mode,
        coherent_advantage_eps_threshold=coherent_thresh,
    )


@dataclass(frozen=True)
class Stage1Result:
    """Eq. (8) Stage 1 Exponent Gate result."""

    g_cl: float
    g_R: float
    g_kappa: float
    g_G_claimed: float
    g_G_effective: float
    data_loading: str
    data_loading_floor_applied: bool
    g_quantum_total: float
    exponent_margin: float
    marginal_threshold: float
    status: str  # "PASS" | "MARGINAL" | "FAIL_ASYMPTOTIC"
    passes_strict_inequality: bool
    claimed_speedup: str
    exponential_claim_valid: Optional[bool]
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_stage1(
    g_cl: float,
    g_kappa: float,
    g_G: float,
    deliverable: str = "functional",
    data_loading: str = "custom",
    claimed_speedup: str = "polynomial",
    marginal_margin: float = DEFAULT_MARGINAL_MARGIN,
) -> Stage1Result:
    """Evaluate the Stage 1 Exponent Gate (Eq. 8): ``g_R + g_kappa + g_G < g_cl``.

    Classifies:
        - ``FAIL_ASYMPTOTIC`` if ``delta_g = g_cl - (g_R + g_kappa + g_G) <= 0``
        - ``MARGINAL`` if ``0 < delta_g <= marginal_margin``
        - ``PASS`` if ``delta_g > marginal_margin``

    Also checks exponential speedup claims: an exponential speedup in system
    size ``n`` requires ``g_Q = g_R + g_kappa + g_G == 0`` (polylogarithmic
    scaling in ``n``). Any strictly positive ``g_Q > 0`` disproves exponential
    speedup (at most polynomial even when ``delta_g > 0``).
    """
    if not math.isfinite(g_cl) or g_cl <= 0.0:
        raise ValueError(f"g_cl must be finite and > 0, got {g_cl!r}.")
    if not math.isfinite(g_kappa) or g_kappa < 0.0:
        raise ValueError(f"g_kappa must be finite and >= 0, got {g_kappa!r}.")
    if not math.isfinite(marginal_margin) or marginal_margin < 0.0:
        raise ValueError(
            f"marginal_margin must be finite and >= 0, got {marginal_margin!r}."
        )
    speedup_norm = claimed_speedup.strip().lower()
    if speedup_norm not in VALID_CLAIMED_SPEEDUPS:
        raise ValueError(
            f"Invalid claimed_speedup {claimed_speedup!r}; expected one of {VALID_CLAIMED_SPEEDUPS}."
        )

    g_R = deliverable_readout_exponent(deliverable)
    g_G_eff, floor_applied = effective_gate_exponent(g_G, data_loading)
    g_total = g_R + float(g_kappa) + g_G_eff
    margin = float(g_cl) - g_total

    notes: List[str] = []
    if floor_applied:
        notes.append(
            f"Non-QRAM circuit loading enforces g_G >= {CIRCUIT_NO_QRAM_G_FLOOR:.1f} "
            f"(elevated claimed g_G={g_G:.2f} -> {g_G_eff:.2f})."
        )
    if data_loading.strip().lower() == "qram_assumed" and g_G_eff < CIRCUIT_NO_QRAM_G_FLOOR:
        notes.append(
            "Assumes QRAM hardware to bypass the g_G >= 0.5 circuit data-loading floor."
        )
    if deliverable.strip().lower() == "full_vector":
        notes.append("Full-vector readout imposes g_R = 1.0 linear lower bound.")

    if margin <= 1e-12:
        status = "FAIL_ASYMPTOTIC"
        passes_strict = False
        notes.append(
            f"Fails Eq. (8): g_Q = {g_total:.3f} >= g_cl = {g_cl:.3f} (margin {margin:+.3f})."
        )
    elif margin <= marginal_margin:
        status = "MARGINAL"
        passes_strict = True
        notes.append(
            f"Marginal Eq. (8) gap: delta_g = {margin:.3f} <= {marginal_margin:.2f}; "
            "crossover size n* ~ eps^(-p/delta_g) is astronomically sensitive to precision."
        )
    else:
        status = "PASS"
        passes_strict = True

    exp_valid: Optional[bool] = None
    if speedup_norm == "exponential":
        exp_valid = (g_total <= 1e-12) and passes_strict
        if not exp_valid:
            if passes_strict:
                notes.append(
                    f"Claimed exponential speedup DISPROVED: g_Q = {g_total:.3f} > 0 "
                    f"(at most polynomial speedup with margin delta_g = {margin:.3f})."
                )
            else:
                notes.append(
                    f"Claimed exponential speedup DISPROVED: g_Q = {g_total:.3f} >= g_cl = {g_cl:.3f} "
                    "(fails readout + conditioning + data-loading gate)."
                )

    return Stage1Result(
        g_cl=float(g_cl),
        g_R=g_R,
        g_kappa=float(g_kappa),
        g_G_claimed=float(g_G),
        g_G_effective=g_G_eff,
        data_loading=data_loading.strip().lower(),
        data_loading_floor_applied=floor_applied,
        g_quantum_total=g_total,
        exponent_margin=margin,
        marginal_threshold=float(marginal_margin),
        status=status,
        passes_strict_inequality=passes_strict,
        claimed_speedup=speedup_norm,
        exponential_claim_valid=exp_valid,
        notes=notes,
    )


def classify_break_even_price(r_star: float) -> Tuple[str, str]:
    """Classify break-even price ``r* = C_cl / G_tot`` against the 3 hardware bands.

    Returns ``(band_code, human_summary)`` where ``band_code`` is one of:
        - ``"IMPOSSIBLE"``:     ``r* < 1.0`` (r_ideal)
        - ``"FAIL_WORK"``:      ``1.0 <= r* < 1.4e8`` (below r_work)
        - ``"PRICE_DECIDED"``:  ``1.4e8 <= r* < 3.4e13`` (between r_work and r_time)
        - ``"PASS_EXASCALE"``:  ``r* >= 3.4e13`` (above r_time)
    """
    if not math.isfinite(r_star) or r_star <= 0.0:
        raise ValueError(f"r_star must be finite and > 0, got {r_star!r}.")
    if r_star < R_IDEAL:
        return (
            "IMPOSSIBLE",
            f"r* = {r_star:.3e} < r_ideal ({R_IDEAL:.1f}): impossible at any hardware price.",
        )
    if r_star < R_WORK:
        return (
            "FAIL_WORK",
            f"r* = {r_star:.3e} < r_work ({R_WORK:.1e}): below fault-tolerant physical work band.",
        )
    if r_star < R_TIME:
        return (
            "PRICE_DECIDED",
            f"r_work ({R_WORK:.1e}) <= r* = {r_star:.3e} < r_time ({R_TIME:.1e}): "
            "price-decided between fault-tolerant work and exascale wall-clock.",
        )
    return (
        "PASS_EXASCALE",
        f"r* = {r_star:.3e} >= r_time ({R_TIME:.1e}): clears exascale wall-clock break-even.",
    )


@dataclass(frozen=True)
class Stage2Result:
    """Eq. (9) Stage 2 Constant-Factor Test, Crossover Size, and Break-Even Price."""

    eps: float
    precision_exponent_p: float
    readout_mode_used: str
    crossover_exists: bool
    log10_n_star_scaling: Optional[float]
    n_star_scaling: Optional[float]
    n_star_overflow: bool
    C_cl: Optional[float]
    G_tot: Optional[float]
    r_star: Optional[float]
    log10_r_star: Optional[float]
    hardware_band: str  # "IMPOSSIBLE" | "FAIL_WORK" | "PRICE_DECIDED" | "PASS_EXASCALE" | "UNSPECIFIED"
    band_summary: str
    ratios_to_bands: Dict[str, Optional[float]]
    log10_gap_to_exascale: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_stage2(
    stage1: Stage1Result,
    eps: float,
    readout_mode: str = "coherent",
    precision_exponent_p: Optional[float] = None,
    C_cl: Optional[float] = None,
    G_tot: Optional[float] = None,
) -> Stage2Result:
    """Evaluate Stage 2 crossover scaling and break-even price ``r*`` (Eq. 9).

    Crossover scaling (Eq. 9):
        ``n* ~ eps^(-p / (g_cl - g_R - g_kappa - g_G))``
    where ``p = 1.0`` for coherent readout and ``p = 2.0`` for sampling readout
    (unless explicitly overridden via ``precision_exponent_p``).

    Break-even price (Eq. 9):
        ``r* = C_cl(n) / G_tot(n)``
    evaluated against ``R_IDEAL = 1.0``, ``R_WORK = 1.4e8``, ``R_TIME = 3.4e13``.
    """
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}.")
    mode = readout_mode.strip().lower()
    if mode not in ("coherent", "sampling"):
        raise ValueError(
            f"readout_mode for Stage 2 must be 'coherent' or 'sampling', got {readout_mode!r}."
        )

    if precision_exponent_p is not None:
        if not math.isfinite(precision_exponent_p) or precision_exponent_p <= 0.0:
            raise ValueError(
                f"precision_exponent_p must be finite and > 0, got {precision_exponent_p!r}."
            )
        p_val = float(precision_exponent_p)
    else:
        p_val = 1.0 if mode == "coherent" else 2.0

    # Crossover size scaling n* ~ eps^(-p / delta_g)
    crossover_exists = stage1.passes_strict_inequality and stage1.exponent_margin > 1e-12
    log10_n_star: Optional[float] = None
    n_star: Optional[float] = None
    n_star_overflow = False
    if crossover_exists:
        if eps >= 1.0:
            log10_n_star = 0.0
            n_star = 1.0
        else:
            log10_n_star = (-p_val / stage1.exponent_margin) * math.log10(float(eps))
            if log10_n_star <= _MAX_SAFE_LOG10:
                n_star = 10.0 ** log10_n_star
            else:
                n_star = None
                n_star_overflow = True

    # Break-even price r* = C_cl / G_tot
    if (C_cl is None) != (G_tot is None):
        raise ValueError("C_cl and G_tot must either both be provided or both be None.")

    r_star: Optional[float] = None
    log10_r_star: Optional[float] = None
    band = "UNSPECIFIED"
    band_summary = "Concrete C_cl and G_tot counts not supplied; Stage 2 price band skipped."
    ratios: Dict[str, Optional[float]] = {
        "vs_r_ideal": None,
        "vs_r_work": None,
        "vs_r_time": None,
    }
    log10_gap_exascale: Optional[float] = None

    if C_cl is not None and G_tot is not None:
        if not math.isfinite(C_cl) or C_cl <= 0.0:
            raise ValueError(f"C_cl must be finite and > 0, got {C_cl!r}.")
        if not math.isfinite(G_tot) or G_tot <= 0.0:
            raise ValueError(f"G_tot must be finite and > 0, got {G_tot!r}.")
        r_star = float(C_cl) / float(G_tot)
        log10_r_star = math.log10(r_star)
        band, band_summary = classify_break_even_price(r_star)
        ratios = {
            "vs_r_ideal": r_star / R_IDEAL,
            "vs_r_work": r_star / R_WORK,
            "vs_r_time": r_star / R_TIME,
        }
        log10_gap_exascale = math.log10(R_TIME) - log10_r_star

    return Stage2Result(
        eps=float(eps),
        precision_exponent_p=p_val,
        readout_mode_used=mode,
        crossover_exists=crossover_exists,
        log10_n_star_scaling=log10_n_star,
        n_star_scaling=n_star,
        n_star_overflow=n_star_overflow,
        C_cl=float(C_cl) if C_cl is not None else None,
        G_tot=float(G_tot) if G_tot is not None else None,
        r_star=r_star,
        log10_r_star=log10_r_star,
        hardware_band=band,
        band_summary=band_summary,
        ratios_to_bands=ratios,
        log10_gap_to_exascale=log10_gap_exascale,
    )


@dataclass(frozen=True)
class AdmissibilityResult:
    """Combined Two-Stage Size-Precision Admissibility Audit Report."""

    verdict: str  # "PASS" | "PRICE_DECIDED" | "MARGINAL" | "FAIL_ASYMPTOTIC" | "FAIL"
    verdict_reason: str
    readout: ReadoutBounds
    stage1: Stage1Result
    stage2: Stage2Result
    hardware_bands: Dict[str, float] = field(default_factory=lambda: dict(HARDWARE_BANDS))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "verdict_reason": self.verdict_reason,
            "readout": self.readout.to_dict(),
            "stage1": self.stage1.to_dict(),
            "stage2": self.stage2.to_dict(),
            "hardware_bands": dict(self.hardware_bands),
        }


def evaluate_admissibility(
    *,
    g_cl: float,
    g_kappa: float,
    g_G: float,
    deliverable: str = "functional",
    D: float = 1.0,
    D_eff: float = 1.0,
    p_succ: float = 1.0,
    f: float = 1.0,
    eps: float = 1e-3,
    C_cl: Optional[float] = None,
    G_tot: Optional[float] = None,
    data_loading: str = "custom",
    readout_mode: str = "auto",
    claimed_speedup: str = "polynomial",
    precision_exponent_p: Optional[float] = None,
    marginal_margin: float = DEFAULT_MARGINAL_MARGIN,
) -> AdmissibilityResult:
    """Run the complete Two-Stage Admissibility Criterion (Eqs. 7, 8, and 9).

    Verdict logic (derived strictly from Stages 1 and 2):
    - If an ``"exponential"`` speedup is claimed and disproved (``g_Q > 0`` or
      asymptotic failure), verdict is ``"FAIL"``.
    - Else if Stage 1 fails (``delta_g <= 0``), verdict is ``"FAIL_ASYMPTOTIC"``.
    - Else if Stage 2 concrete counts fall below ``r_work`` (``IMPOSSIBLE`` or
      ``FAIL_WORK``), verdict is ``"FAIL"``.
    - Else if Stage 1 is ``MARGINAL``, verdict is ``"MARGINAL"``.
    - Else if Stage 2 falls in ``[r_work, r_time)``, verdict is ``"PRICE_DECIDED"``.
    - Else verdict is ``"PASS"`` (clears both Stage 1 and Stage 2 exascale band,
      or clears Stage 1 when concrete resource counts are omitted).
    """
    readout = compute_readout_bounds(
        deliverable=deliverable,
        D=D,
        D_eff=D_eff,
        p_succ=p_succ,
        f=f,
        eps=eps,
    )
    stage1 = evaluate_stage1(
        g_cl=g_cl,
        g_kappa=g_kappa,
        g_G=g_G,
        deliverable=deliverable,
        data_loading=data_loading,
        claimed_speedup=claimed_speedup,
        marginal_margin=marginal_margin,
    )

    rmode = readout_mode.strip().lower()
    if rmode not in VALID_READOUT_MODES:
        raise ValueError(
            f"Invalid readout_mode {readout_mode!r}; expected one of {VALID_READOUT_MODES}."
        )
    effective_rmode = readout.best_mode if rmode == "auto" else rmode

    stage2 = evaluate_stage2(
        stage1=stage1,
        eps=eps,
        readout_mode=effective_rmode,
        precision_exponent_p=precision_exponent_p,
        C_cl=C_cl,
        G_tot=G_tot,
    )

    # Combine Stage 1 and Stage 2 deterministically into overall verdict
    if stage1.claimed_speedup == "exponential" and stage1.exponential_claim_valid is False:
        if stage1.status == "FAIL_ASYMPTOTIC":
            verdict = "FAIL"
            reason = (
                f"Disproved exponential speedup claim: g_Q={stage1.g_quantum_total:.2f} >= "
                f"g_cl={stage1.g_cl:.2f} (fails readout + conditioning gate; at most polynomial "
                "even under idealized functional assumptions)."
            )
        else:
            verdict = "FAIL"
            reason = (
                f"Disproved exponential speedup claim: g_Q={stage1.g_quantum_total:.2f} > 0 "
                f"(at most polynomial speedup with delta_g={stage1.exponent_margin:.2f}; "
                f"Stage 2 band: {stage2.hardware_band})."
            )
    elif stage1.status == "FAIL_ASYMPTOTIC":
        verdict = "FAIL_ASYMPTOTIC"
        reason = (
            f"Fails Stage 1 Exponent Gate (Eq. 8): g_R({stage1.g_R:.2f}) + "
            f"g_kappa({stage1.g_kappa:.2f}) + g_G({stage1.g_G_effective:.2f}) = "
            f"{stage1.g_quantum_total:.2f} >= g_cl({stage1.g_cl:.2f})."
        )
    elif stage2.hardware_band in ("IMPOSSIBLE", "FAIL_WORK"):
        verdict = "FAIL"
        reason = (
            f"Passes Stage 1 (delta_g={stage1.exponent_margin:.2f}) but fails Stage 2 "
            f"constant-factor test: {stage2.band_summary}"
        )
    elif stage1.status == "MARGINAL":
        verdict = "MARGINAL"
        reason = (
            f"Marginal Stage 1 exponent gap (delta_g={stage1.exponent_margin:.3f} <= "
            f"{stage1.marginal_threshold:.2f}); precision-driven crossover size explodes."
        )
    elif stage2.hardware_band == "PRICE_DECIDED":
        verdict = "PRICE_DECIDED"
        reason = (
            f"Passes Stage 1 (delta_g={stage1.exponent_margin:.2f}); Stage 2 is "
            f"price-decided ({stage2.band_summary})."
        )
    elif stage2.hardware_band == "PASS_EXASCALE":
        verdict = "PASS"
        reason = (
            f"Passes Stage 1 (delta_g={stage1.exponent_margin:.2f}) and Stage 2 "
            f"exascale band (r*={stage2.r_star:.2e} >= r_time={R_TIME:.1e})."
        )
    else:
        verdict = "PASS"
        reason = (
            f"Passes Stage 1 Exponent Gate (delta_g={stage1.exponent_margin:.2f}); "
            "provide C_cl and G_tot for Stage 2 hardware-band verification."
        )

    return AdmissibilityResult(
        verdict=verdict,
        verdict_reason=reason,
        readout=readout,
        stage1=stage1,
        stage2=stage2,
    )


def required_classical_exponent_for_band(
    n_ref: float,
    n_target: float,
    r_star_ref: float,
    g_quantum: float,
    target_band: float = R_TIME,
) -> float:
    """Compute critical classical exponent ``g_cl*`` needed for ``r*(n_target) >= target_band``.

    Under power-law scaling ``r*(n) = r*(n_ref) * (n / n_ref)^(g_cl - g_quantum)``:
        ``g_cl* = g_quantum + log(target_band / r_star_ref) / log(n_target / n_ref)``
    """
    if n_ref <= 0.0 or n_target <= n_ref:
        raise ValueError(f"Expected 0 < n_ref < n_target, got n_ref={n_ref}, n_target={n_target}.")
    if r_star_ref <= 0.0 or target_band <= 0.0:
        raise ValueError("r_star_ref and target_band must be positive.")
    if g_quantum < 0.0:
        raise ValueError(f"g_quantum must be >= 0, got {g_quantum}.")
    delta_g_req = math.log(target_band / r_star_ref) / math.log(n_target / n_ref)
    return float(g_quantum) + delta_g_req
