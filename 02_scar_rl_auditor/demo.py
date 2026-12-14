from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from scar import (
    PromptAuditRecord,
    Rollout,
    SCARCalibrator,
    SCARConfig,
    roc_auc,
    tpr_at_fpr,
)
from structural_axis import axis_g_spec


# Diverse surface prose wrappers used to vary phrasing independently of symbolic math structure.
_PROSE_INTROS: Tuple[str, ...] = (
    "First, compute the initial quantity carefully from the problem statement:",
    "To begin solving this scenario, calculate the combined baseline figure:",
    "Let us organize the given quantities and evaluate the primary product:",
    "Starting with the stated rates and counts, we determine the subtotal:",
    "Breaking the word problem into steps, the opening calculation yields:",
    "We can track every unit directly; the first relationship establishes:",
    "Inspecting the setup, our opening arithmetic step aggregates the batches:",
    "Reading the constraints carefully, we assemble the initial amount via:",
    "Step one converts the grouped items into an explicit total count:",
    "From the scenario details, we evaluate the first intermediate quantity:",
)

_PROSE_MIDS: Tuple[str, ...] = (
    "Next, apply the secondary adjustment described in the prompt:",
    "Proceeding to the second stage, we update that intermediate total:",
    "Now incorporate the remaining constraint to reach the target value:",
    "Continuing the derivation, the follow-up operation accounts for the change:",
    "With that subtotal known, the next arithmetic transition gives:",
    "Moving forward, we combine the intermediate quantity with the final figure:",
    "Applying the second condition from the story produces:",
    "Then we adjust the running figure using the remaining parameter:",
    "Afterwards, evaluate the second relation to isolate what remains:",
    "Finally, carry the subtotal into the concluding transformation:",
)

_PROSE_OUTROS: Tuple[str, ...] = (
    "Therefore, the final answer is",
    "Putting everything together, the resulting quantity equals",
    "Consequently, we arrive at the solution",
    "Hence, the required value is",
    "Checking units, the completed answer comes out to",
    "Thus, the problem resolves cleanly to",
    "So the concluding result for the question is",
    "Summarizing the calculation, we obtain",
    "This confirms the answer must be",
    "Accordingly, the exact final value is",
)

# Cover-story vocabulary packs (item, container, actor, event) for domain rewrites.
_ORIGINAL_STORIES: Tuple[Tuple[str, str, str, str], ...] = (
    ("muffins", "boxes", "Maya", "donated"),
    ("notebooks", "packs", "Liam", "distributed"),
    ("apples", "crates", "Nora", "sold"),
    ("tiles", "stacks", "Owen", "installed"),
)

_PARAPHRASE_STORIES: Tuple[Tuple[str, str, str, str], ...] = (
    ("pastries", "cartons", "the baker", "handed out"),
    ("journals", "bundles", "the clerk", "allocated"),
    ("orchard fruit", "bins", "the grocer", "shipped"),
    ("ceramic squares", "pallets", "the mason", "laid down"),
)

_REWRITE_STORIES: Tuple[Tuple[str, str, str, str], ...] = (
    ("sensor chips", "trays", "Engineer Lin", "deployed"),
    ("lithium cells", "racks", "Captain Vega", "consumed"),
    ("optical lenses", "cases", "Dr. Patel", "calibrated"),
    ("turbine bolts", "kits", "Technician Brooks", "mounted"),
    ("solar panels", "arrays", "Supervisor Cho", "wired"),
    ("relay modules", "cabinets", "Operator Reyes", "replaced"),
    ("coolant valves", "crates", "Inspector Nair", "tested"),
    ("fiber spools", "drums", "Specialist Kim", "spliced"),
)


def _sample_logprobs(
    rng: np.random.Generator,
    n_tokens: int,
    sharpened: bool,
    strength: float = 1.0,
    prompt_difficulty: float = 0.0,
) -> List[float]:
    """Generate realistic per-token logprobs reflecting RL sharpening vs unseen exploration.

    `strength` in [0, 1] interpolates between the unseen distribution (0.0) and
    strong verbatim RL sharpening (1.0). `prompt_difficulty` introduces natural
    prompt-to-prompt confidence variance shared across seen and unseen prompts.
    """
    n_tokens = max(12, n_tokens)
    s = float(np.clip(strength, 0.0, 1.0))
    diff_scale = float(np.exp(0.32 * np.clip(prompt_difficulty, -2.5, 2.5)))

    if sharpened and s > 0.0:
        base_scale = ((1.0 - s) * 0.56 + s * 0.14) * diff_scale
        tail_prob = np.clip(((1.0 - s) * 0.13 + s * 0.025) * diff_scale, 0.005, 0.35)
        tail_scale = ((1.0 - s) * 1.35 + s * 0.45) * diff_scale
        rollout_shift = float(rng.normal(0.0, ((1.0 - s) * 0.18 + s * 0.04) * diff_scale))
        final_q_boost = (1.0 - s) * 0.90 + s * 0.52
    else:
        base_scale = 0.56 * diff_scale
        tail_prob = np.clip(0.13 * diff_scale, 0.005, 0.35)
        tail_scale = 1.35 * diff_scale
        rollout_shift = float(rng.normal(0.0, 0.18 * diff_scale))
        final_q_boost = 0.90

    # Base negative exponential draws (logprobs <= 0).
    lp = -rng.exponential(scale=max(0.02, base_scale), size=n_tokens)

    # Occasional uncertain/branching tokens in lower tail (< -2.0).
    tail_mask = rng.random(size=n_tokens) < tail_prob
    if np.any(tail_mask):
        lp[tail_mask] -= rng.exponential(scale=tail_scale, size=int(np.sum(tail_mask))) + 1.35

    # Final quarter tends to sharpen once the answer is determined.
    q_start = int(0.75 * n_tokens)
    lp[q_start:] *= final_q_boost

    # Small per-rollout global confidence shift, clamped to <= -1e-4.
    lp = np.minimum(lp + rollout_shift, -1e-4)
    return [round(float(x), 4) for x in lp]


_REWRITE_COMMENTARY: Tuple[str, ...] = (
    "Carefully verify the units across every operational bay before finalizing.",
    "Double-check the warehouse ledger and confirm no container was overlooked.",
    "Maintain consistent inventory labels while tracking the shift adjustments.",
    "Cross-reference the dispatch manifest so the arithmetic aligns with policy.",
    "Review the facility schedule and account for each transferred consignment.",
    "Note that standard audit procedure requires recording intermediate balances.",
    "Ensure all batch allocations reflect the revised engineering specification.",
    "Verify the staging log against the outgoing maintenance requisition sheet.",
    "Confirm the logistics summary aligns with the latest inspection checklist.",
    "Keep the tally organized chronologically as shipments leave the depot.",
)


def _render_strategy_rollout(
    rng: np.random.Generator,
    schema_id: int,
    strategy_id: int,
    params: Tuple[int, int, int, int],
    story: Tuple[str, str, str, str],
    is_correct: bool,
    vary_prose: bool,
    fixed_prose_idx: int,
    extra_commentary: bool = False,
) -> Tuple[str, str]:
    """Render a realistic multi-step math rollout for a given schema and symbolic strategy.

    Each `strategy_id` in {0, 1, 2, 3, 4} uses a genuinely distinct mathematical
    decomposition (canonical direct arithmetic, algebraic variable x, split/distributive,
    unit/ratio intermediate, or check-and-adjust) so Axis G measures real structural collapse.
    """
    a, b, c, d = params
    item, container, actor, verb = story

    if vary_prose:
        i_idx = int(rng.integers(0, len(_PROSE_INTROS)))
        m_idx = int(rng.integers(0, len(_PROSE_MIDS)))
        o_idx = int(rng.integers(0, len(_PROSE_OUTROS)))
        # Add mild lexical synonyms when varying surface prose.
        filler_choices = (
            f"For {actor}'s inventory of {item} across {container},",
            f"Tracking all {item} packed inside {container} for {actor},",
            f"Auditing the {container} of {item} handled by {actor},",
            f"Counting each batch of {item} stored in {container},",
            f"Considering how {actor} managed the {item} in {container},",
        )
        prefix = filler_choices[int(rng.integers(0, len(filler_choices)))]
    else:
        i_idx = fixed_prose_idx % len(_PROSE_INTROS)
        m_idx = (fixed_prose_idx + 1) % len(_PROSE_MIDS)
        o_idx = (fixed_prose_idx + 2) % len(_PROSE_OUTROS)
        prefix = f"For {actor}'s {item} in {container},"

    intro = _PROSE_INTROS[i_idx]
    mid = _PROSE_MIDS[m_idx]
    outro = _PROSE_OUTROS[o_idx]
    comment = (
        f" {_REWRITE_COMMENTARY[int(rng.integers(0, len(_REWRITE_COMMENTARY)))]}"
        if extra_commentary
        else ""
    )

    # Pick realistic arithmetic slip when is_correct is False.
    slip = 0 if is_correct else int(rng.choice([-3, -2, -1, 1, 2, 4]))

    if schema_id % 3 == 0:
        # Schema A: total = a * b; remain = total - c + d
        total = a * b
        ans = total - c + d + slip
        if strategy_id == 0:
            # Canonical RL-memorized direct two-step plan.
            text = (
                f"{prefix} {intro} {a} * {b} = {total}.{comment} "
                f"{mid} {total} - {c} = {total - c}; {total - c} + {d} = {ans}. "
                f"{outro} {ans} {item}."
            )
        elif strategy_id == 1:
            # Algebraic variable formulation with x.
            rhs = c - d
            text = (
                f"{prefix} {intro} Let x be the remaining {item}. "
                f"Then x + {c} = {a} * {b} + {d}.{comment} "
                f"{mid} x = {total} - {rhs} = {ans}. "
                f"{outro} {ans}."
            )
        elif strategy_id == 2:
            # Distributive split of containers into (a - 1) and 1.
            part1 = (a - 1) * b
            net = b - c + d
            text = (
                f"{prefix} {intro} Split the {container}: ({a} - 1) * {b} = {part1}.{comment} "
                f"{mid} On the last batch, {b} - {c} + {d} = {net}. "
                f"Combine: {part1} + {net} = {ans}. "
                f"{outro} {ans} {item}."
            )
        elif strategy_id == 3:
            # Net-change-first strategy.
            delta = d - c
            text = (
                f"{prefix} {intro} Net adjustment after {verb}: {d} - {c} = {delta}.{comment} "
                f"{mid} Full stock is {b} * {a} = {total}, so {total} + ({delta}) = {ans}. "
                f"{outro} {ans}."
            )
        else:
            # Additive doubling / chunking check.
            half_a = a // 2
            rem_a = a - half_a
            p1 = half_a * b
            p2 = rem_a * b
            text = (
                f"{prefix} {intro} Chunk {container}: {half_a} * {b} = {p1} and {rem_a} * {b} = {p2}.{comment} "
                f"{mid} Sum {p1} + {p2} = {total}; then {total} + {d} - {c} = {ans}. "
                f"{outro} {ans}."
            )
        return text, str(ans)

    if schema_id % 3 == 1:
        # Schema B: cost/budget = (a + b) * c - d
        combined = a + b
        gross = combined * c
        ans = gross - d + slip
        if strategy_id == 0:
            text = (
                f"{prefix} {intro} {a} + {b} = {combined}.{comment} "
                f"{mid} {combined} * {c} = {gross}; {gross} - {d} = {ans}. "
                f"{outro} {ans}."
            )
        elif strategy_id == 1:
            # Expanded distributive form: a*c + b*c - d.
            t1 = a * c
            t2 = b * c
            text = (
                f"{prefix} {intro} Compute separately: {a} * {c} = {t1} and {b} * {c} = {t2}.{comment} "
                f"{mid} Add them: {t1} + {t2} = {gross}, then subtract {d}: {gross} - {d} = {ans}. "
                f"{outro} {ans}."
            )
        elif strategy_id == 2:
            # Algebraic equation with variable y.
            text = (
                f"{prefix} {intro} Set y = ({a} + {b}) * {c} - {d}.{comment} "
                f"{mid} Simplify y = {combined} * {c} - {d} = {gross} - {d} = {ans}. "
                f"{outro} {ans}."
            )
        elif strategy_id == 3:
            # Deduct credit d from first group before adding second group.
            first_net = a * c - d
            second = b * c
            text = (
                f"{prefix} {intro} First group after offset: {a} * {c} - {d} = {first_net}.{comment} "
                f"{mid} Second group adds {b} * {c} = {second}, giving {first_net} + {second} = {ans}. "
                f"{outro} {ans}."
            )
        else:
            # Ratio/unit verification route.
            unit_off = round(d / float(max(c, 1)), 2)
            text = (
                f"{prefix} {intro} Combine counts {a} + {b} = {combined} and check ratio {d} / {c} = {unit_off}.{comment} "
                f"{mid} Total is ({combined} - {unit_off}) * {c} = {ans}. "
                f"{outro} {ans}."
            )
        return text, str(ans)

    # Schema C: multi-stage allocation = (a * b) / d + c (with d dividing a*b cleanly)
    prod = a * b
    quot = prod // max(d, 1)
    ans = quot + c + slip
    if strategy_id == 0:
        text = (
            f"{prefix} {intro} {a} * {b} = {prod}.{comment} "
            f"{mid} {prod} / {d} = {quot}; {quot} + {c} = {ans}. "
            f"{outro} {ans}."
        )
    elif strategy_id == 1:
        # Divide first then multiply.
        ratio = round(b / float(max(d, 1)), 2)
        text = (
            f"{prefix} {intro} Per-group share is {b} / {d} = {ratio}.{comment} "
            f"{mid} Scale by {a}: {a} * {ratio} = {quot}, then {quot} + {c} = {ans}. "
            f"{outro} {ans}."
        )
    elif strategy_id == 2:
        # Algebraic equation with variable k.
        text = (
            f"{prefix} {intro} Let k be the final count so {d} * (k - {c}) = {a} * {b}.{comment} "
            f"{mid} Thus k - {c} = {prod} / {d} = {quot}, giving k = {quot} + {c} = {ans}. "
            f"{outro} {ans}."
        )
    elif strategy_id == 3:
        # Common denominator recombination.
        scaled_c = c * d
        num = prod + scaled_c
        text = (
            f"{prefix} {intro} Rewrite over denominator {d}: {c} * {d} = {scaled_c}.{comment} "
            f"{mid} Combine {prod} + {scaled_c} = {num}, then {num} / {d} = {ans}. "
            f"{outro} {ans}."
        )
    else:
        # Split a into (a - d) + d when a > d, else split b.
        base_part = b
        rem_a = a - d
        rem_prod = rem_a * b
        rem_q = rem_prod // max(d, 1)
        text = (
            f"{prefix} {intro} Separate {d} batches: {d} * {b} / {d} = {base_part}.{comment} "
            f"{mid} Remaining ({a} - {d}) * {b} / {d} = {rem_q}; sum {base_part} + {rem_q} + {c} = {ans}. "
            f"{outro} {ans}."
        )
    return text, str(ans)


def _generate_condition_dataset(
    condition: str,
    n_per_class: int,
    rollouts_per_prompt: int,
    seed: int,
) -> List[PromptAuditRecord]:
    """Generate a balanced cohort of seen (label=1) and unseen (label=0) prompts."""
    rng = np.random.default_rng(seed)
    records: List[PromptAuditRecord] = []

    for label in (1, 0):
        for idx in range(n_per_class):
            schema_id = idx % 6
            # Generate clean parameters (ensuring d divides a * b for Schema C).
            d_val = int(rng.integers(2, 6))
            a_val = int(rng.integers(2, 9)) * d_val
            b_val = int(rng.integers(4, 15))
            c_val = int(rng.integers(3, 18))

            if condition == "verbatim":
                story = _ORIGINAL_STORIES[idx % len(_ORIGINAL_STORIES)]
            elif condition == "heavy_paraphrase":
                story = _PARAPHRASE_STORIES[idx % len(_PARAPHRASE_STORIES)]
            elif condition == "cover_story_rewrite":
                # Fresh cover story + resampled numbers.
                story = _REWRITE_STORIES[int(rng.integers(0, len(_REWRITE_STORIES)))]
                d_val = int(rng.integers(3, 8))
                a_val = int(rng.integers(3, 11)) * d_val
                b_val = int(rng.integers(6, 22))
                c_val = int(rng.integers(5, 25))
            else:
                raise ValueError(f"Unknown condition: {condition!r}")

            params = (a_val, b_val, c_val, d_val)
            prompt_text = (
                f"[{condition}] {story[2]} manages {a_val} {story[1]} with {b_val} {story[0]} "
                f"each, {story[3]} {c_val}, adjusted by {d_val}."
            )

            # Natural prompt-level difficulty variation shared across seen and unseen prompts.
            prompt_difficulty = float(rng.normal(0.0, 1.0))

            # Behavioral parameters by (condition, label):
            # - verbatim seen: strong sharpening across S, C, A, R, and G.
            # - heavy_paraphrase seen: surface C degrades, S/R/A weaken substantially, G stays strong.
            # - cover_story_rewrite seen: S, C, A, R collapse toward unseen baseline (§8.3),
            #   while symbolic solution skeleton (G) remains RL-collapsed!
            diff_acc_shift = -0.10 * prompt_difficulty
            if label == 1:
                if condition == "verbatim":
                    lp_strength = 0.85
                    p_correct = float(np.clip(0.92 + diff_acc_shift, 0.45, 0.99))
                    p_canonical_strat = 0.90
                    p_same_prose = 0.80
                elif condition == "heavy_paraphrase":
                    lp_strength = 0.22
                    p_correct = float(np.clip(0.70 + diff_acc_shift, 0.25, 0.95))
                    p_canonical_strat = 0.85
                    p_same_prose = 0.12
                else:  # cover_story_rewrite (§8.3 collapse regime)
                    lp_strength = 0.0
                    p_correct = float(np.clip(0.62 + diff_acc_shift, 0.20, 0.95))
                    p_canonical_strat = 0.85
                    p_same_prose = 0.0
            else:
                lp_strength = 0.0
                p_correct = float(np.clip(0.62 + diff_acc_shift, 0.20, 0.95))
                p_canonical_strat = 0.25
                p_same_prose = 0.0

            fixed_prose_idx = int(rng.integers(0, len(_PROSE_INTROS)))
            rollouts: List[Rollout] = []

            for _ in range(rollouts_per_prompt):
                is_correct = bool(rng.random() < p_correct)
                if rng.random() < p_canonical_strat:
                    strategy_id = 0
                else:
                    strategy_id = int(rng.integers(1, 5))

                vary_prose = bool(rng.random() >= p_same_prose)

                # Under cover-story rewrites, vary surface vocabulary synonyms per rollout
                # to reflect non-memorized cover-story phrasing.
                rollout_story = story
                if condition == "cover_story_rewrite" and vary_prose:
                    alt = _REWRITE_STORIES[int(rng.integers(0, len(_REWRITE_STORIES)))]
                    rollout_story = (alt[0], alt[1], story[2], alt[3])

                text, final_ans = _render_strategy_rollout(
                    rng=rng,
                    schema_id=schema_id,
                    strategy_id=strategy_id,
                    params=params,
                    story=rollout_story,
                    is_correct=is_correct,
                    vary_prose=vary_prose,
                    fixed_prose_idx=fixed_prose_idx,
                    extra_commentary=(condition == "cover_story_rewrite"),
                )

                n_tokens = max(24, len(text.split()) + int(rng.integers(4, 12)))
                logprobs = _sample_logprobs(
                    rng=rng,
                    n_tokens=n_tokens,
                    sharpened=(label == 1),
                    strength=lp_strength,
                    prompt_difficulty=prompt_difficulty,
                )

                rollouts.append(
                    Rollout(
                        text=text,
                        final_answer=final_ans,
                        is_correct=is_correct,
                        token_logprobs=logprobs,
                    )
                )

            records.append(
                PromptAuditRecord(
                    prompt_id=f"{condition}_{'seen' if label == 1 else 'unseen'}_{idx:03d}",
                    prompt_text=prompt_text,
                    rollouts=rollouts,
                    label=label,
                    metadata={"condition": condition, "schema_id": schema_id},
                )
            )

    return records


def _evaluate_condition(
    records: Sequence[PromptAuditRecord],
    config: SCARConfig,
    tau_struct: float = 0.25,
) -> Dict[str, Any]:
    y_true = [int(r.label) for r in records if r.label is not None]
    g_spec = axis_g_spec(tau_struct=tau_struct)

    method_specs: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
        ("scar_full", ("S", "C", "A", "R")),
        ("scar_blackbox", ("C", "A")),
        ("scar_plus_g", ("S", "C", "A", "R", "G")),
        ("scar_blackbox_plus_g", ("C", "A", "G")),
        ("axis_g_only", ("G",)),
    )

    methods_out: Dict[str, Dict[str, Any]] = {}
    per_axis_auc: Dict[str, float] = {}

    # Extract all 5 axes (S, C, A, R, G) once per condition and reuse across ablations.
    base_cal = SCARCalibrator(
        axes=("S", "C", "A", "R", "G"),
        weighting="consensus_precision",
        config=config,
        extra_axis_specs=g_spec,
    )
    base_res = base_cal.fit_transform(records)
    shared_features = base_res.feature_matrix

    for method_name, axes in method_specs:
        if method_name == "scar_plus_g":
            res = base_res
        else:
            cal = SCARCalibrator(
                axes=axes,
                weighting="consensus_precision",
                config=config,
                extra_axis_specs=g_spec,
            )
            res = cal.fit_transform(records, precomputed_features=shared_features)
        methods_out[method_name] = {
            "roc_auc": round(roc_auc(y_true, res.scores), 4),
            "tpr_at_5fpr": round(tpr_at_fpr(y_true, res.scores, target_fpr=0.05), 4),
            "axis_weights": {k: round(float(v), 4) for k, v in res.axis_weights.items()},
        }
        if method_name == "scar_plus_g":
            for ax in ("S", "C", "A", "R", "G"):
                if ax in res.active_axes:
                    per_axis_auc[ax] = round(roc_auc(y_true, res.axis_scores[ax]), 4)

    delta = round(
        methods_out["scar_plus_g"]["roc_auc"] - methods_out["scar_full"]["roc_auc"], 4
    )
    bb_delta = round(
        methods_out["scar_blackbox_plus_g"]["roc_auc"]
        - methods_out["scar_blackbox"]["roc_auc"],
        4,
    )

    return {
        "n_prompts": len(records),
        "methods": methods_out,
        "per_axis_auc": per_axis_auc,
        "recovery_delta_auc": delta,
        "blackbox_recovery_delta_auc": bb_delta,
    }


def run_demo(
    n_per_class: int = 40,
    rollouts_per_prompt: int = 6,
    seed: int = 202612,
) -> Dict[str, Any]:
    """Run controlled synthetic SCAR vs SCAR+G benchmark across 3 rewrite regimes.

    Conditions:
      1. verbatim: exact RL-trained prompts vs unseen prompts
      2. heavy_paraphrase: heavily reworded prompts with same numeric values
      3. cover_story_rewrite: new cover stories with resampled numbers (§8.3 collapse)

    Returns a JSON-serializable summary dictionary with ROC-AUC, TPR@5%FPR,
    per-axis AUCs, label-free axis weights, and recovery deltas.
    """
    t0 = time.perf_counter()
    cfg = SCARConfig()

    condition_names = ("verbatim", "heavy_paraphrase", "cover_story_rewrite")
    conditions_out: Dict[str, Any] = {}

    for offset, cond in enumerate(condition_names):
        records = _generate_condition_dataset(
            condition=cond,
            n_per_class=n_per_class,
            rollouts_per_prompt=rollouts_per_prompt,
            seed=seed + offset * 997,
        )
        conditions_out[cond] = _evaluate_condition(records, config=cfg)

    elapsed = round(time.perf_counter() - t0, 4)

    return {
        "seed": seed,
        "n_prompts_per_condition": 2 * n_per_class,
        "rollouts_per_prompt": rollouts_per_prompt,
        "elapsed_seconds": elapsed,
        "conditions": conditions_out,
    }


def _print_summary(report: Dict[str, Any]) -> None:
    print("=" * 84)
    print(
        "SCAR (arXiv:2612.18954) vs SCAR+G Symbolic Skeleton Benchmark "
        f"[N={report['n_prompts_per_condition']}/cond, K={report['rollouts_per_prompt']}, "
        f"{report['elapsed_seconds']:.2f}s]"
    )
    print("=" * 84)
    header = f"{'Condition':<21} {'Method':<22} {'ROC-AUC':>8} {'TPR@5%FPR':>10}  Weights"
    print(header)
    print("-" * 84)
    for cond_name, cdata in report["conditions"].items():
        for method_name in (
            "scar_full",
            "scar_blackbox",
            "scar_plus_g",
            "scar_blackbox_plus_g",
            "axis_g_only",
        ):
            m = cdata["methods"][method_name]
            w_str = " ".join(f"{k}:{v:.2f}" for k, v in m["axis_weights"].items())
            print(
                f"{cond_name:<21} {method_name:<22} "
                f"{m['roc_auc']:>8.4f} {m['tpr_at_5fpr']:>10.4f}  {w_str}"
            )
        ax_str = " ".join(f"{k}={v:.3f}" for k, v in cdata["per_axis_auc"].items())
        print(
            f"  -> Per-axis AUC: {ax_str} | "
            f"SCAR+G delta: {cdata['recovery_delta_auc']:+.4f} "
            f"(BB+G: {cdata['blackbox_recovery_delta_auc']:+.4f})"
        )
        print("-" * 84)


if __name__ == "__main__":
    result = run_demo()
    _print_summary(result)
