from __future__ import annotations

"""
Adaptive Visual KV-Cache Eviction, Onset-Locked Entropy-Spike Control, and
Blind-Survival Confidence Scoring for Vision-Language Models (arXiv:2612.18988).

Components:
  1. PostPrefillImageKVEvictor:
       Physically evicts image-token KV entries post-prefill, tracks exact
       active token/byte savings (~69% when image tokens dominate prefill),
       and maintains a lightweight host-offloaded visual store for selective
       top-k salient patch re-hydration.
  2. OnsetLockedEntropyController:
       Monitors next-token Shannon entropy delta `Delta_H = H_t - H_baseline`
       during decode. When `Delta_H > threshold`, locks onset detection,
       raises a hallucination warning, and triggers selective image-KV
       re-hydration before re-scoring the current step.
  3. BlindSurvivalConfidenceScorer:
       Training-free VLM confidence metric combining sighted-vs-blinded
       answer agreement and KL divergence `D_KL(P_sighted || P_blinded)`,
       evaluated via exact Mann-Whitney / rank-based AUROC.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import rankdata

from vlm_simulator import (
    CaptionExample,
    CausalVLM,
    KVCache,
    NUM_OBJECTS,
    PrefillOutput,
    QAExample,
    kl_divergence,
    shannon_entropy,
)


# ---------------------------------------------------------------------------
# 1. Post-Prefill Image-KV Evictor
# ---------------------------------------------------------------------------

@dataclass
class KVMemoryStats:
    """Exact token and byte accounting for KV-cache eviction & re-hydration."""

    full_prefill_tokens: int
    evicted_image_tokens: int
    active_tokens_after_eviction: int
    full_prefill_bytes: int
    active_bytes_after_eviction: int
    rehydrated_image_tokens: int = 0
    step_active_tokens: List[int] = field(default_factory=list)
    step_full_tokens: List[int] = field(default_factory=list)
    step_active_bytes: List[int] = field(default_factory=list)
    step_full_bytes: List[int] = field(default_factory=list)

    @property
    def prefill_token_savings_pct(self) -> float:
        if self.full_prefill_tokens == 0:
            return 0.0
        return 100.0 * (1.0 - self.active_tokens_after_eviction / self.full_prefill_tokens)

    @property
    def prefill_byte_savings_pct(self) -> float:
        if self.full_prefill_bytes == 0:
            return 0.0
        return 100.0 * (1.0 - self.active_bytes_after_eviction / self.full_prefill_bytes)

    @property
    def mean_decode_token_savings_pct(self) -> float:
        if not self.step_full_tokens or sum(self.step_full_tokens) == 0:
            return self.prefill_token_savings_pct
        return 100.0 * (1.0 - sum(self.step_active_tokens) / sum(self.step_full_tokens))

    @property
    def mean_decode_byte_savings_pct(self) -> float:
        if not self.step_full_bytes or sum(self.step_full_bytes) == 0:
            return self.prefill_byte_savings_pct
        return 100.0 * (1.0 - sum(self.step_active_bytes) / sum(self.step_full_bytes))


class PostPrefillImageKVEvictor:
    """
    Evicts image-token KV slices from active decode memory immediately after
    prefill while offloading visual KV slices to a host backup for optional
    selective re-hydration when decode-time entropy spikes.
    """

    def __init__(self, rehydrate_top_k_ratio: float = 0.28) -> None:
        if not (0.0 < rehydrate_top_k_ratio <= 1.0):
            raise ValueError("rehydrate_top_k_ratio must be in (0.0, 1.0].")
        self.rehydrate_top_k_ratio = rehydrate_top_k_ratio
        self._offloaded_image_kv: Optional[KVCache] = None
        self._bytes_per_token: int = 0
        self._full_prefill_tokens: int = 0
        self._stats: Optional[KVMemoryStats] = None

    @property
    def stats(self) -> Optional[KVMemoryStats]:
        return self._stats

    @property
    def has_offloaded_visuals(self) -> bool:
        return self._offloaded_image_kv is not None and self._offloaded_image_kv.seq_len > 0

    def evict(self, kv_cache: KVCache) -> Tuple[KVCache, KVMemoryStats]:
        """
        Physically drop all `role == 'image'` entries from `kv_cache`.
        Returns `(compacted_active_cache, memory_stats)`.
        """
        full_tokens = kv_cache.seq_len
        full_bytes = kv_cache.nbytes
        self._full_prefill_tokens = full_tokens
        self._bytes_per_token = full_bytes // max(full_tokens, 1)

        keep_indices = [i for i, r in enumerate(kv_cache.token_roles) if r != "image"]
        img_indices = [i for i, r in enumerate(kv_cache.token_roles) if r == "image"]

        active_cache = KVCache(
            keys=[k[:, keep_indices, :].copy() for k in kv_cache.keys],
            values=[v[:, keep_indices, :].copy() for v in kv_cache.values],
            token_roles=[kv_cache.token_roles[i] for i in keep_indices],
            token_regions=[kv_cache.token_regions[i] for i in keep_indices],
            token_saliency=[kv_cache.token_saliency[i] for i in keep_indices],
            original_indices=[kv_cache.original_indices[i] for i in keep_indices],
        )

        self._offloaded_image_kv = KVCache(
            keys=[k[:, img_indices, :].copy() for k in kv_cache.keys],
            values=[v[:, img_indices, :].copy() for v in kv_cache.values],
            token_roles=[kv_cache.token_roles[i] for i in img_indices],
            token_regions=[kv_cache.token_regions[i] for i in img_indices],
            token_saliency=[kv_cache.token_saliency[i] for i in img_indices],
            original_indices=[kv_cache.original_indices[i] for i in img_indices],
        )

        self._stats = KVMemoryStats(
            full_prefill_tokens=full_tokens,
            evicted_image_tokens=len(img_indices),
            active_tokens_after_eviction=active_cache.seq_len,
            full_prefill_bytes=full_bytes,
            active_bytes_after_eviction=active_cache.nbytes,
        )
        return active_cache, self._stats

    def rehydrate_selective(
        self,
        active_cache: KVCache,
        top_k_ratio: Optional[float] = None,
        target_region: Optional[int] = None,
    ) -> Tuple[KVCache, int]:
        """
        Selectively restore the most salient visual patch KV entries from host
        offload into `active_cache`, sorted back into original sequence order.
        Returns `(rehydrated_cache, num_restored_tokens)`.
        """
        if self._offloaded_image_kv is None or self._offloaded_image_kv.seq_len == 0:
            return active_cache, 0

        ratio = self.rehydrate_top_k_ratio if top_k_ratio is None else top_k_ratio
        off = self._offloaded_image_kv
        n_img = off.seq_len
        k_keep = max(1, min(n_img, int(np.ceil(n_img * ratio))))

        scores = np.array(off.token_saliency, dtype=np.float64)
        if target_region is not None:
            reg_bonus = np.array(
                [0.5 if r == target_region else 0.0 for r in off.token_regions],
                dtype=np.float64,
            )
            scores = scores + reg_bonus

        # Pick top-k salient image indices and restore in original position order
        if k_keep >= n_img:
            sel = list(range(n_img))
        else:
            top_idx = np.argpartition(scores, -k_keep)[-k_keep:]
            sel = sorted(int(i) for i in top_idx)

        # Merge restored image KV with current active KV sorted by original_indices
        merged_orig = [off.original_indices[i] for i in sel] + list(active_cache.original_indices)
        order = np.argsort(merged_orig, kind="stable")

        merged_keys: List[np.ndarray] = []
        merged_vals: List[np.ndarray] = []
        for l_idx in range(active_cache.num_layers):
            k_cat = np.concatenate([off.keys[l_idx][:, sel, :], active_cache.keys[l_idx]], axis=1)
            v_cat = np.concatenate([off.values[l_idx][:, sel, :], active_cache.values[l_idx]], axis=1)
            merged_keys.append(k_cat[:, order, :].copy())
            merged_vals.append(v_cat[:, order, :].copy())

        merged_roles = [off.token_roles[i] for i in sel] + list(active_cache.token_roles)
        merged_regions = [off.token_regions[i] for i in sel] + list(active_cache.token_regions)
        merged_saliency = [off.token_saliency[i] for i in sel] + list(active_cache.token_saliency)

        rehydrated = KVCache(
            keys=merged_keys,
            values=merged_vals,
            token_roles=[merged_roles[int(i)] for i in order],
            token_regions=[merged_regions[int(i)] for i in order],
            token_saliency=[merged_saliency[int(i)] for i in order],
            original_indices=[merged_orig[int(i)] for i in order],
        )

        # Clear offloaded store to avoid double re-hydration
        self._offloaded_image_kv = None
        if self._stats is not None:
            self._stats.rehydrated_image_tokens += len(sel)

        return rehydrated, len(sel)

    def record_decode_step(self, active_cache: KVCache, decode_step_idx: int) -> None:
        """Log exact active vs full-KV token and byte footprint for one decode step."""
        if self._stats is None:
            return
        full_tokens_now = self._full_prefill_tokens + decode_step_idx + 1
        full_bytes_now = full_tokens_now * self._bytes_per_token
        self._stats.step_active_tokens.append(active_cache.seq_len)
        self._stats.step_full_tokens.append(full_tokens_now)
        self._stats.step_active_bytes.append(active_cache.nbytes)
        self._stats.step_full_bytes.append(full_bytes_now)


# ---------------------------------------------------------------------------
# 2. Onset-Locked Entropy-Spike Controller
# ---------------------------------------------------------------------------

@dataclass
class EntropyStepEvent:
    """Diagnostic record for one decode step monitored by the controller."""

    step: int
    entropy: float
    baseline_entropy: float
    delta_h: float
    rel_delta_h: float
    triggered_rehydration: bool
    hallucination_warning: bool


@dataclass
class ControllerDecision:
    """Action returned by `OnsetLockedEntropyController.observe()`."""

    should_rehydrate: bool
    hallucination_warning: bool
    delta_h: float
    rel_delta_h: float
    reason: str


class OnsetLockedEntropyController:
    """
    Onset-Locked Entropy-Spike Controller for post-prefill visual KV eviction.

    Monitors next-token Shannon entropy delta `Delta_H = H_t - H_baseline`
    relative to the sighted baseline step entropy `H_baseline`. When
    `Delta_H > delta_h_threshold` (and relative increase exceeds `rel_threshold`),
    the controller locks onset detection, raises a hallucination warning, and
    signals selective image-KV re-hydration.
    """

    def __init__(
        self,
        delta_h_threshold: float = 0.35,
        rel_delta_threshold: float = 0.35,
        baseline_entropy: Optional[float] = None,
    ) -> None:
        self.delta_h_threshold = float(delta_h_threshold)
        self.rel_delta_threshold = float(rel_delta_threshold)
        self.baseline_entropy: Optional[float] = baseline_entropy
        self.onset_locked: bool = False
        self.onset_step: Optional[int] = None
        self.hallucination_warning: bool = False
        self.rehydration_triggered: bool = False
        self.history: List[EntropyStepEvent] = []

    def anchor_baseline(self, entropy: float) -> None:
        """Anchor the sighted baseline step entropy H_baseline."""
        self.baseline_entropy = float(entropy)

    def observe(self, step: int, current_entropy: float) -> ControllerDecision:
        """
        Evaluate Shannon entropy at `step`. If `baseline_entropy` has not yet
        been anchored, anchors it at `current_entropy` (sighted onset step 0).
        """
        if self.baseline_entropy is None:
            self.baseline_entropy = float(current_entropy)
            evt = EntropyStepEvent(
                step=step,
                entropy=float(current_entropy),
                baseline_entropy=self.baseline_entropy,
                delta_h=0.0,
                rel_delta_h=0.0,
                triggered_rehydration=False,
                hallucination_warning=False,
            )
            self.history.append(evt)
            return ControllerDecision(
                should_rehydrate=False,
                hallucination_warning=False,
                delta_h=0.0,
                rel_delta_h=0.0,
                reason="anchored_baseline",
            )

        base = self.baseline_entropy
        delta_h = float(current_entropy - base)
        rel_delta_h = float(delta_h / max(base, 1e-6))

        spike_detected = (
            delta_h > self.delta_h_threshold and rel_delta_h > self.rel_delta_threshold
        )

        should_rehydrate = False
        warning_now = False
        reason = "nominal"

        if spike_detected and not self.onset_locked:
            self.onset_locked = True
            self.onset_step = step
            self.hallucination_warning = True
            self.rehydration_triggered = True
            should_rehydrate = True
            warning_now = True
            reason = (
                f"onset_entropy_spike(Delta_H={delta_h:+.3f} nats, "
                f"rel={rel_delta_h * 100:+.1f}% > thresh)"
            )
        elif spike_detected:
            self.hallucination_warning = True
            warning_now = True
            reason = "sustained_high_entropy"

        self.history.append(
            EntropyStepEvent(
                step=step,
                entropy=float(current_entropy),
                baseline_entropy=base,
                delta_h=delta_h,
                rel_delta_h=rel_delta_h,
                triggered_rehydration=should_rehydrate,
                hallucination_warning=warning_now,
            )
        )
        return ControllerDecision(
            should_rehydrate=should_rehydrate,
            hallucination_warning=warning_now,
            delta_h=delta_h,
            rel_delta_h=rel_delta_h,
            reason=reason,
        )


# ---------------------------------------------------------------------------
# Integrated Decode Runners (Full KV / Static Eviction / Adaptive Eviction)
# ---------------------------------------------------------------------------

@dataclass
class QADecodeResult:
    predicted_option_idx: int
    correct: bool
    entropy: float
    probs: np.ndarray
    kv_token_savings_pct: float
    kv_byte_savings_pct: float
    rehydration_triggered: bool
    hallucination_warning: bool
    mid_depth_v2q_attn: float
    frozen_grounding_norm: float


@dataclass
class CaptionDecodeResult:
    predicted_objects: List[int]
    ground_truth_objects: Tuple[int, ...]
    recall: float
    hallucination_rate: float
    step_entropies: List[float]
    mean_entropy: float
    kv_token_savings_pct: float
    kv_byte_savings_pct: float
    rehydration_triggered: bool
    onset_step: Optional[int]
    hallucination_warning: bool


def decode_qa_example(
    vlm: CausalVLM,
    example: QAExample,
    policy: str = "full",
    question_first: bool = False,
    delta_h_threshold: float = 0.35,
    rel_delta_threshold: float = 0.35,
    rehydrate_top_k_ratio: float = 0.28,
    baseline_entropy: float = 0.64,
    prefill_out: Optional[PrefillOutput] = None,
) -> QADecodeResult:
    """
    Decode an Option-based QA example under one of three KV policies:
      - "full": retain full KV cache (baseline sighted)
      - "static_evict": evict all image KVs post-prefill (blinded decode)
      - "adaptive": evict image KVs post-prefill + Onset-Locked Entropy Controller
    """
    pf: PrefillOutput = (
        prefill_out
        if prefill_out is not None
        else vlm.prefill(
            example.scene,
            mode="qa",
            qa_example=example,
            question_first=question_first,
        )
    )
    kv_work = pf.kv_cache.clone()
    x_dec = vlm.build_decode_token(example.target_region, mode="qa")

    if policy == "full":
        _, probs, ent = vlm.decode_step(
            x_dec, kv_work, commit_to_cache=True, target_region=example.target_region,
            restrict_options=example.options,
        )
        pred = int(np.argmax(probs))
        return QADecodeResult(
            predicted_option_idx=pred,
            correct=(pred == example.correct_option_idx),
            entropy=ent,
            probs=probs,
            kv_token_savings_pct=0.0,
            kv_byte_savings_pct=0.0,
            rehydration_triggered=False,
            hallucination_warning=False,
            mid_depth_v2q_attn=pf.mid_depth_v2q_attn,
            frozen_grounding_norm=pf.frozen_grounding_norm,
        )

    evictor = PostPrefillImageKVEvictor(rehydrate_top_k_ratio=rehydrate_top_k_ratio)
    active_kv, stats = evictor.evict(kv_work)

    if policy == "static_evict":
        _, probs, ent = vlm.decode_step(
            x_dec, active_kv, commit_to_cache=True, target_region=example.target_region,
            restrict_options=example.options,
        )
        evictor.record_decode_step(active_kv, decode_step_idx=0)
        pred = int(np.argmax(probs))
        return QADecodeResult(
            predicted_option_idx=pred,
            correct=(pred == example.correct_option_idx),
            entropy=ent,
            probs=probs,
            kv_token_savings_pct=stats.mean_decode_token_savings_pct,
            kv_byte_savings_pct=stats.mean_decode_byte_savings_pct,
            rehydration_triggered=False,
            hallucination_warning=False,
            mid_depth_v2q_attn=pf.mid_depth_v2q_attn,
            frozen_grounding_norm=pf.frozen_grounding_norm,
        )

    if policy == "adaptive":
        controller = OnsetLockedEntropyController(
            delta_h_threshold=delta_h_threshold,
            rel_delta_threshold=rel_delta_threshold,
            baseline_entropy=baseline_entropy,
        )
        # Speculative decode probe without committing yet so we can re-run if spike occurs
        _, probs, ent = vlm.decode_step(
            x_dec, active_kv, commit_to_cache=False, target_region=example.target_region,
            restrict_options=example.options,
        )
        decision = controller.observe(step=0, current_entropy=ent)
        if decision.should_rehydrate and evictor.has_offloaded_visuals:
            active_kv, _ = evictor.rehydrate_selective(
                active_kv, target_region=example.target_region
            )
            _, probs, ent = vlm.decode_step(
                x_dec, active_kv, commit_to_cache=True, target_region=example.target_region,
                restrict_options=example.options,
            )
        else:
            # Commit normal evicted decode step
            _, probs, ent = vlm.decode_step(
                x_dec, active_kv, commit_to_cache=True, target_region=example.target_region,
                restrict_options=example.options,
            )
        evictor.record_decode_step(active_kv, decode_step_idx=0)
        pred = int(np.argmax(probs))
        return QADecodeResult(
            predicted_option_idx=pred,
            correct=(pred == example.correct_option_idx),
            entropy=ent,
            probs=probs,
            kv_token_savings_pct=stats.mean_decode_token_savings_pct,
            kv_byte_savings_pct=stats.mean_decode_byte_savings_pct,
            rehydration_triggered=controller.rehydration_triggered,
            hallucination_warning=controller.hallucination_warning,
            mid_depth_v2q_attn=pf.mid_depth_v2q_attn,
            frozen_grounding_norm=pf.frozen_grounding_norm,
        )

    raise ValueError(f"Unknown policy: {policy}")


def decode_caption_example(
    vlm: CausalVLM,
    example: CaptionExample,
    policy: str = "full",
    delta_h_threshold: float = 0.35,
    rel_delta_threshold: float = 0.35,
    rehydrate_top_k_ratio: float = 0.28,
    prefill_out: Optional[PrefillOutput] = None,
) -> CaptionDecodeResult:
    """
    Decode a multi-region Dense Captioning example under:
      - "full": Full KV cache across all 5 visual regions
      - "static_evict": Evict image KVs immediately after prefill (blinded)
      - "adaptive": Step 0 anchors sighted prefill baseline entropy, then image KVs
        are evicted and Onset-Locked Entropy Controller monitors steps 1..4,
        triggering selective top-k salient image-KV re-hydration on entropy spike.
    """
    pf = (
        prefill_out
        if prefill_out is not None
        else vlm.prefill(example.scene, mode="caption", question_first=False)
    )
    kv_work = pf.kv_cache.clone()
    gt_objs = example.ground_truth_objects
    gt_set = set(gt_objs)

    predicted: List[int] = []
    step_entropies: List[float] = []

    if policy == "full":
        kv = kv_work
        for reg in example.target_regions:
            x_dec = vlm.build_decode_token(reg, mode="caption", prev_object_ids=predicted)
            _, probs, ent = vlm.decode_step(x_dec, kv, commit_to_cache=True, target_region=reg)
            pred = int(np.argmax(probs))
            predicted.append(pred)
            step_entropies.append(ent)

        recall = float(np.mean([int(p == g) for p, g in zip(predicted, gt_objs)]))
        hall_rate = float(np.mean([int(p not in gt_set) for p in predicted]))
        return CaptionDecodeResult(
            predicted_objects=predicted,
            ground_truth_objects=gt_objs,
            recall=recall,
            hallucination_rate=hall_rate,
            step_entropies=step_entropies,
            mean_entropy=float(np.mean(step_entropies)),
            kv_token_savings_pct=0.0,
            kv_byte_savings_pct=0.0,
            rehydration_triggered=False,
            onset_step=None,
            hallucination_warning=False,
        )

    evictor = PostPrefillImageKVEvictor(rehydrate_top_k_ratio=rehydrate_top_k_ratio)

    if policy == "static_evict":
        active_kv, stats = evictor.evict(kv_work)
        for step_idx, reg in enumerate(example.target_regions):
            x_dec = vlm.build_decode_token(reg, mode="caption", prev_object_ids=predicted)
            _, probs, ent = vlm.decode_step(x_dec, active_kv, commit_to_cache=True, target_region=reg)
            evictor.record_decode_step(active_kv, decode_step_idx=step_idx)
            pred = int(np.argmax(probs))
            predicted.append(pred)
            step_entropies.append(ent)

        recall = float(np.mean([int(p == g) for p, g in zip(predicted, gt_objs)]))
        hall_rate = float(np.mean([int(p not in gt_set) for p in predicted]))
        return CaptionDecodeResult(
            predicted_objects=predicted,
            ground_truth_objects=gt_objs,
            recall=recall,
            hallucination_rate=hall_rate,
            step_entropies=step_entropies,
            mean_entropy=float(np.mean(step_entropies)),
            kv_token_savings_pct=stats.mean_decode_token_savings_pct,
            kv_byte_savings_pct=stats.mean_decode_byte_savings_pct,
            rehydration_triggered=False,
            onset_step=None,
            hallucination_warning=False,
        )

    if policy == "adaptive":
        controller = OnsetLockedEntropyController(
            delta_h_threshold=delta_h_threshold,
            rel_delta_threshold=rel_delta_threshold,
        )
        # Step 0 emitted directly from sighted prefill pass -> anchors H_baseline online
        first_reg = example.target_regions[0]
        x0 = vlm.build_decode_token(first_reg, mode="caption", prev_object_ids=[])
        _, p0, h0 = vlm.decode_step(x0, kv_work, commit_to_cache=True, target_region=first_reg)
        controller.observe(step=0, current_entropy=h0)
        predicted.append(int(np.argmax(p0)))
        step_entropies.append(h0)

        # Post-prefill eviction of all image KV tokens
        active_kv, stats = evictor.evict(kv_work)
        evictor.record_decode_step(kv_work, decode_step_idx=0)

        # Subsequent caption phrases decoded under onset-locked entropy monitoring
        for step_idx, reg in enumerate(example.target_regions[1:], start=1):
            x_dec = vlm.build_decode_token(reg, mode="caption", prev_object_ids=predicted)
            _, probs, ent = vlm.decode_step(
                x_dec, active_kv, commit_to_cache=False, target_region=reg
            )
            decision = controller.observe(step=step_idx, current_entropy=ent)
            if decision.should_rehydrate and evictor.has_offloaded_visuals:
                active_kv, _ = evictor.rehydrate_selective(active_kv)
                _, probs, ent = vlm.decode_step(
                    x_dec, active_kv, commit_to_cache=True, target_region=reg
                )
            else:
                _, probs, ent = vlm.decode_step(
                    x_dec, active_kv, commit_to_cache=True, target_region=reg
                )
            evictor.record_decode_step(active_kv, decode_step_idx=step_idx)
            predicted.append(int(np.argmax(probs)))
            step_entropies.append(ent)

        recall = float(np.mean([int(p == g) for p, g in zip(predicted, gt_objs)]))
        hall_rate = float(np.mean([int(p not in gt_set) for p in predicted]))
        return CaptionDecodeResult(
            predicted_objects=predicted,
            ground_truth_objects=gt_objs,
            recall=recall,
            hallucination_rate=hall_rate,
            step_entropies=step_entropies,
            mean_entropy=float(np.mean(step_entropies)),
            kv_token_savings_pct=stats.mean_decode_token_savings_pct,
            kv_byte_savings_pct=stats.mean_decode_byte_savings_pct,
            rehydration_triggered=controller.rehydration_triggered,
            onset_step=controller.onset_step,
            hallucination_warning=controller.hallucination_warning,
        )

    raise ValueError(f"Unknown policy: {policy}")


# ---------------------------------------------------------------------------
# 3. Blind-Survival Confidence Scorer (Training-Free)
# ---------------------------------------------------------------------------

@dataclass
class BlindSurvivalScore:
    """Training-free confidence diagnostic from sighted vs blinded decoding."""

    sighted_pred: int
    blinded_pred: int
    agreement: float  # 1.0 if sighted and blinded argmax match, else 0.0
    kl_divergence: float  # D_KL(P_sighted || P_blinded)
    entropy_shift: float  # H(P_blinded) - H(P_sighted)
    sighted_max_prob: float
    confidence: float  # Combined training-free Blind-Survival Confidence in (0, 1]


def compute_auroc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """
    Exact Mann-Whitney U / rank-based AUROC using scipy.stats.rankdata.
    Zero sklearn dependency; handles tied scores accurately.
    """
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("AUROC requires at least one positive and one negative example.")
    ranks = rankdata(s)
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    u_stat = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


class BlindSurvivalConfidenceScorer:
    """
    Training-free confidence estimator leveraging arXiv:2612.18988's frozen-grounding
    property: reliable visual answers survive decode-time image-KV blinding with
    answer agreement and minimal `D_KL(P_sighted || P_blinded)`, whereas weakly
    grounded / error-prone predictions exhibit higher KL divergence and flips.
    """

    def __init__(
        self,
        kl_scale: float = 250.0,
        agreement_weight: float = 0.65,
    ) -> None:
        self.kl_scale = float(kl_scale)
        self.agreement_weight = float(agreement_weight)

    def score_distributions(
        self,
        p_sighted: np.ndarray,
        p_blinded: np.ndarray,
    ) -> BlindSurvivalScore:
        """Compute Blind-Survival Confidence directly from sighted & blinded distributions."""
        pred_s = int(np.argmax(p_sighted))
        pred_b = int(np.argmax(p_blinded))
        agree = 1.0 if pred_s == pred_b else 0.0
        kl = kl_divergence(p_sighted, p_blinded)
        h_s = shannon_entropy(p_sighted)
        h_b = shannon_entropy(p_blinded)
        max_p = float(np.max(p_sighted))

        # Pure sighted-vs-blinded survival term: agreement * exp(-kl_scale * KL)
        survival = float(np.exp(-self.kl_scale * kl))
        base = self.agreement_weight * agree + (1.0 - self.agreement_weight) * (1.0 - min(1.0, kl * 50.0))
        confidence = float(np.clip(base * survival, 0.0, 1.0))

        return BlindSurvivalScore(
            sighted_pred=pred_s,
            blinded_pred=pred_b,
            agreement=agree,
            kl_divergence=kl,
            entropy_shift=float(h_b - h_s),
            sighted_max_prob=max_p,
            confidence=confidence,
        )

    def score_qa_example(
        self,
        vlm: CausalVLM,
        example: QAExample,
        question_first: bool = False,
    ) -> Tuple[BlindSurvivalScore, bool]:
        """Run sighted and blinded decode on `example`; return `(score, is_sighted_correct)`."""
        pf = vlm.prefill(
            example.scene,
            mode="qa",
            qa_example=example,
            question_first=question_first,
        )
        x_dec = vlm.build_decode_token(example.target_region, mode="qa")

        _, p_sighted, _ = vlm.decode_step(
            x_dec, pf.kv_cache.clone(), commit_to_cache=False, restrict_options=example.options
        )
        evictor = PostPrefillImageKVEvictor()
        blind_kv, _ = evictor.evict(pf.kv_cache)
        _, p_blinded, _ = vlm.decode_step(
            x_dec, blind_kv, commit_to_cache=False, restrict_options=example.options
        )

        bs = self.score_distributions(p_sighted, p_blinded)
        is_correct = bs.sighted_pred == example.correct_option_idx
        return bs, is_correct

    def evaluate_dataset(
        self,
        vlm: CausalVLM,
        examples: Sequence[QAExample],
        question_first: bool = False,
    ) -> Dict[str, float]:
        """Evaluate Blind-Survival Confidence AUROC across a QA dataset."""
        y_true: List[int] = []
        conf_scores: List[float] = []
        kls_correct: List[float] = []
        kls_wrong: List[float] = []
        agree_correct: List[float] = []
        agree_wrong: List[float] = []

        for ex in examples:
            bs, is_correct = self.score_qa_example(vlm, ex, question_first=question_first)
            y_true.append(int(is_correct))
            conf_scores.append(bs.confidence)
            if is_correct:
                kls_correct.append(bs.kl_divergence)
                agree_correct.append(bs.agreement)
            else:
                kls_wrong.append(bs.kl_divergence)
                agree_wrong.append(bs.agreement)

        auroc = compute_auroc(y_true, conf_scores)
        return {
            "num_examples": float(len(examples)),
            "sighted_accuracy": float(np.mean(y_true)),
            "blind_survival_auroc": auroc,
            "mean_kl_correct": float(np.mean(kls_correct)) if kls_correct else 0.0,
            "mean_kl_incorrect": float(np.mean(kls_wrong)) if kls_wrong else 0.0,
            "agreement_correct": float(np.mean(agree_correct)) if agree_correct else 0.0,
            "agreement_incorrect": float(np.mean(agree_wrong)) if agree_wrong else 0.0,
            "mean_confidence_correct": float(
                np.mean([c for c, y in zip(conf_scores, y_true) if y == 1])
            ),
            "mean_confidence_incorrect": float(
                np.mean([c for c, y in zip(conf_scores, y_true) if y == 0])
            ),
        }
