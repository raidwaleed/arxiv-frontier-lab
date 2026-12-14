from __future__ import annotations

"""
Zero-top-level-torch-import HuggingFace DynamicCache / past_key_values adapter
and decode hook for Qwen2.5-VL, InternVL3, and LLaVA (arXiv:2612.18988).

Designed via duck typing so it:
  1. Works with zero `torch` / `transformers` imports at module load time
     (runs natively on NumPy arrays or mock DynamicCache objects in tests).
  2. Seamlessly handles real PyTorch tensors and HuggingFace `DynamicCache`
     (both transformers v4.4x `key_cache`/`value_cache` and v4.5x `layers`
     layouts, as well as legacy tuple-of-tuples `past_key_values`) when
     deployed inside a live HuggingFace VLM generation loop.
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from adaptive_kv import OnsetLockedEntropyController
from vlm_simulator import shannon_entropy, softmax


# ---------------------------------------------------------------------------
# Model Family Special-Token Specifications
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VLMFamilySpec:
    """Visual token conventions for supported HuggingFace VLM families."""

    name: str
    image_token_id: int
    vision_start_id: Optional[int]
    vision_end_id: Optional[int]
    kv_seq_dim: int = 2  # Standard HF layout: [batch, num_kv_heads, seq_len, head_dim]
    default_num_layers: int = 28


MODEL_SPECS: Dict[str, VLMFamilySpec] = {
    "qwen2.5-vl": VLMFamilySpec(
        name="qwen2.5-vl",
        image_token_id=151655,  # <|image_pad|>
        vision_start_id=151652,  # <|vision_start|>
        vision_end_id=151653,  # <|vision_end|>
        kv_seq_dim=2,
        default_num_layers=28,
    ),
    "internvl3": VLMFamilySpec(
        name="internvl3",
        image_token_id=151667,  # <IMG_CONTEXT>
        vision_start_id=151665,  # <img>
        vision_end_id=151666,  # </img>
        kv_seq_dim=2,
        default_num_layers=28,
    ),
    "llava": VLMFamilySpec(
        name="llava",
        image_token_id=32000,  # <image>
        vision_start_id=None,
        vision_end_id=None,
        kv_seq_dim=2,
        default_num_layers=32,
    ),
}


# ---------------------------------------------------------------------------
# Backend-Agnostic Array / Tensor Helpers (Zero Top-Level Torch Imports)
# ---------------------------------------------------------------------------

def _is_torch_tensor(obj: Any) -> bool:
    cls = type(obj)
    return cls.__module__.startswith("torch") and hasattr(obj, "detach")


def _to_numpy_1d(arr: Any) -> np.ndarray:
    if _is_torch_tensor(arr):
        np_arr = arr.detach().cpu().numpy()
    else:
        np_arr = np.asarray(arr)
    if np_arr.ndim == 2:
        np_arr = np_arr[0]
    return np_arr.reshape(-1)


def _tensor_nbytes(tensor: Any) -> int:
    if _is_torch_tensor(tensor):
        return int(tensor.numel() * tensor.element_size())
    return int(np.asarray(tensor).nbytes)


def _seq_len(tensor: Any, seq_dim: int = 2) -> int:
    return int(tensor.shape[seq_dim])


def _slice_seq(tensor: Any, indices: Sequence[int], seq_dim: int = 2) -> Any:
    if _is_torch_tensor(tensor):
        import torch  # Lazy import ONLY if caller actually supplies a torch.Tensor

        idx_t = torch.tensor(list(indices), dtype=torch.long, device=tensor.device)
        return tensor.index_select(seq_dim, idx_t)
    arr = np.asarray(tensor)
    return np.take(arr, list(indices), axis=seq_dim).copy()


def _concat_seq(tensors: Sequence[Any], seq_dim: int = 2) -> Any:
    first = tensors[0]
    if _is_torch_tensor(first):
        import torch  # Lazy import ONLY when torch tensors are present

        return torch.cat(list(tensors), dim=seq_dim)
    return np.concatenate([np.asarray(t) for t in tensors], axis=seq_dim)


def _offload_tensor(tensor: Any) -> Any:
    if _is_torch_tensor(tensor):
        return tensor.detach().to("cpu", non_blocking=False).clone()
    return np.asarray(tensor).copy()


def _restore_to_device(offloaded: Any, reference: Any) -> Any:
    if _is_torch_tensor(offloaded) and _is_torch_tensor(reference):
        return offloaded.to(device=reference.device, dtype=reference.dtype)
    return np.asarray(offloaded, dtype=np.asarray(reference).dtype)


def _compute_kv_l2_saliency(key_tensor: Any, seq_dim: int = 2) -> np.ndarray:
    """Fallback visual patch saliency from L2 norm of mid-layer keys."""
    if _is_torch_tensor(key_tensor):
        arr = key_tensor.detach().cpu().float().numpy()
    else:
        arr = np.asarray(key_tensor, dtype=np.float32)
    # Move seq_dim to axis 0 and compute L2 norm over remaining dims
    moved = np.moveaxis(arr, seq_dim, 0)
    flat = moved.reshape(moved.shape[0], -1)
    return np.linalg.norm(flat, axis=-1)


# ---------------------------------------------------------------------------
# Visual Token Span Detection (Including Question-First Guard)
# ---------------------------------------------------------------------------

@dataclass
class VisualTokenSpan:
    """Located visual vs text token indices in a VLM prefill sequence."""

    model_family: str
    seq_len: int
    image_indices: List[int]
    text_indices: List[int]
    leading_text_count: int
    trailing_text_count: int
    is_question_first: bool

    @property
    def num_image_tokens(self) -> int:
        return len(self.image_indices)

    @property
    def image_fraction(self) -> float:
        if self.seq_len == 0:
            return 0.0
        return float(len(self.image_indices) / self.seq_len)


class VisualTokenSpanLocator:
    """
    Locates visual token positions from `input_ids` for Qwen2.5-VL, InternVL3,
    and LLaVA, and automatically detects `Question-First` prompt orderings
    where post-prefill eviction would sever causal visual grounding.
    """

    def __init__(self, model_family: str = "qwen2.5-vl") -> None:
        key = model_family.lower()
        if key not in MODEL_SPECS:
            raise ValueError(
                f"Unsupported model_family '{model_family}'. "
                f"Choose from: {sorted(MODEL_SPECS.keys())}."
            )
        self.spec: VLMFamilySpec = MODEL_SPECS[key]

    def locate(self, input_ids: Any, min_trailing_question_tokens: int = 4) -> VisualTokenSpan:
        ids = _to_numpy_1d(input_ids)
        seq_len = int(ids.shape[0])

        vision_ids = {self.spec.image_token_id}
        if self.spec.vision_start_id is not None:
            vision_ids.add(self.spec.vision_start_id)
        if self.spec.vision_end_id is not None:
            vision_ids.add(self.spec.vision_end_id)

        image_indices = [i for i, tok in enumerate(ids.tolist()) if int(tok) in vision_ids]
        image_set = set(image_indices)
        text_indices = [i for i in range(seq_len) if i not in image_set]

        if not image_indices:
            return VisualTokenSpan(
                model_family=self.spec.name,
                seq_len=seq_len,
                image_indices=[],
                text_indices=text_indices,
                leading_text_count=len(text_indices),
                trailing_text_count=0,
                is_question_first=False,
            )

        first_img = image_indices[0]
        last_img = image_indices[-1]
        leading_text = sum(1 for i in text_indices if i < first_img)
        trailing_text = sum(1 for i in text_indices if i > last_img)

        # Question-First ordering places the question BEFORE the image, leaving
        # too few trailing question tokens to freeze visual grounding during prefill.
        is_qf = (leading_text > trailing_text) and (trailing_text < min_trailing_question_tokens)

        return VisualTokenSpan(
            model_family=self.spec.name,
            seq_len=seq_len,
            image_indices=image_indices,
            text_indices=text_indices,
            leading_text_count=leading_text,
            trailing_text_count=trailing_text,
            is_question_first=is_qf,
        )


# ---------------------------------------------------------------------------
# Lightweight Mock DynamicCache (For Torch-Free Testing & Verification)
# ---------------------------------------------------------------------------

class MockDynamicCache:
    """
    Minimal duck-typed replica of `transformers.cache_utils.DynamicCache`
    for testing HF adapter eviction & re-hydration without PyTorch installed.
    """

    def __init__(
        self,
        key_cache: Optional[List[np.ndarray]] = None,
        value_cache: Optional[List[np.ndarray]] = None,
    ) -> None:
        self.key_cache: List[np.ndarray] = list(key_cache) if key_cache is not None else []
        self.value_cache: List[np.ndarray] = list(value_cache) if value_cache is not None else []
        self._seen_tokens: int = (
            int(self.key_cache[0].shape[2]) if self.key_cache else 0
        )

    def __len__(self) -> int:
        return len(self.key_cache)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if not self.key_cache or layer_idx >= len(self.key_cache):
            return 0
        return int(self.key_cache[layer_idx].shape[2])

    @property
    def nbytes(self) -> int:
        return int(
            sum(k.nbytes + v.nbytes for k, v in zip(self.key_cache, self.value_cache))
        )


# ---------------------------------------------------------------------------
# HuggingFace DynamicCache / past_key_values Adapter
# ---------------------------------------------------------------------------

@dataclass
class _OffloadedHFCache:
    keys: List[Any]
    values: List[Any]
    original_image_indices: List[int]
    saliency: np.ndarray


class HFDynamicCacheAdapter:
    """
    Drop-in adapter operating on HuggingFace `DynamicCache` (v4.4x & v4.5x) or
    legacy tuple `past_key_values` to evict and selectively re-hydrate visual
    KV cache entries with exact token and byte accounting.
    """

    def __init__(self, seq_dim: int = 2) -> None:
        self.seq_dim = seq_dim
        self._offloaded: Optional[_OffloadedHFCache] = None
        self._active_orig_indices: List[int] = []
        self._full_prefill_tokens: int = 0
        self._full_prefill_bytes: int = 0

    @staticmethod
    def _extract_layers(past_key_values: Any) -> Tuple[str, List[Any], List[Any]]:
        """Detect HF cache layout and return `(kind, keys_list, values_list)`."""
        if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
            return "dynamic_v44", list(past_key_values.key_cache), list(past_key_values.value_cache)
        if hasattr(past_key_values, "layers"):
            ks = [layer.keys for layer in past_key_values.layers]
            vs = [layer.values for layer in past_key_values.layers]
            return "dynamic_v45", ks, vs
        if isinstance(past_key_values, (tuple, list)):
            ks = [pair[0] for pair in past_key_values]
            vs = [pair[1] for pair in past_key_values]
            return "legacy_tuple", ks, vs
        raise TypeError(f"Unsupported past_key_values type: {type(past_key_values).__name__}")

    @staticmethod
    def _write_back(
        past_key_values: Any,
        kind: str,
        new_keys: List[Any],
        new_values: List[Any],
        new_seq_len: int,
    ) -> Any:
        if kind == "dynamic_v44":
            past_key_values.key_cache = new_keys
            past_key_values.value_cache = new_values
            if hasattr(past_key_values, "_seen_tokens"):
                past_key_values._seen_tokens = new_seq_len
            return past_key_values
        if kind == "dynamic_v45":
            for layer, k, v in zip(past_key_values.layers, new_keys, new_values):
                layer.keys = k
                layer.values = v
            return past_key_values
        return tuple((k, v) for k, v in zip(new_keys, new_values))

    @property
    def has_offloaded(self) -> bool:
        return self._offloaded is not None and len(self._offloaded.original_image_indices) > 0

    def evict_image_tokens(
        self,
        past_key_values: Any,
        span: VisualTokenSpan,
        saliency_scores: Optional[Sequence[float]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Evict visual KV slices specified by `span.image_indices` and offload them
        to host memory for optional entropy-triggered re-hydration.
        """
        kind, ks, vs = self._extract_layers(past_key_values)
        if not ks:
            return past_key_values, {"evicted_tokens": 0, "byte_savings_pct": 0.0}

        full_tokens = _seq_len(ks[0], self.seq_dim)
        full_bytes = sum(_tensor_nbytes(k) + _tensor_nbytes(v) for k, v in zip(ks, vs))
        self._full_prefill_tokens = full_tokens
        self._full_prefill_bytes = full_bytes

        if not span.image_indices:
            self._active_orig_indices = list(range(full_tokens))
            return past_key_values, {
                "full_tokens": full_tokens,
                "active_tokens": full_tokens,
                "evicted_tokens": 0,
                "full_bytes": full_bytes,
                "active_bytes": full_bytes,
                "token_savings_pct": 0.0,
                "byte_savings_pct": 0.0,
            }

        keep_idx = span.text_indices
        img_idx = span.image_indices

        new_ks: List[Any] = []
        new_vs: List[Any] = []
        off_ks: List[Any] = []
        off_vs: List[Any] = []

        for k, v in zip(ks, vs):
            new_ks.append(_slice_seq(k, keep_idx, self.seq_dim))
            new_vs.append(_slice_seq(v, keep_idx, self.seq_dim))
            off_ks.append(_offload_tensor(_slice_seq(k, img_idx, self.seq_dim)))
            off_vs.append(_offload_tensor(_slice_seq(v, img_idx, self.seq_dim)))

        if saliency_scores is not None:
            sal = np.asarray(saliency_scores, dtype=np.float64)
        else:
            mid_layer = len(off_ks) // 2
            sal = _compute_kv_l2_saliency(off_ks[mid_layer], self.seq_dim)

        self._offloaded = _OffloadedHFCache(
            keys=off_ks,
            values=off_vs,
            original_image_indices=list(img_idx),
            saliency=sal,
        )
        self._active_orig_indices = list(keep_idx)

        updated = self._write_back(past_key_values, kind, new_ks, new_vs, len(keep_idx))
        active_bytes = sum(_tensor_nbytes(k) + _tensor_nbytes(v) for k, v in zip(new_ks, new_vs))

        return updated, {
            "full_tokens": full_tokens,
            "active_tokens": len(keep_idx),
            "evicted_tokens": len(img_idx),
            "full_bytes": full_bytes,
            "active_bytes": active_bytes,
            "token_savings_pct": 100.0 * (1.0 - len(keep_idx) / max(full_tokens, 1)),
            "byte_savings_pct": 100.0 * (1.0 - active_bytes / max(full_bytes, 1)),
        }

    def rehydrate_image_tokens(
        self,
        past_key_values: Any,
        top_k_ratio: float = 0.25,
    ) -> Tuple[Any, int]:
        """
        Restore the top-`top_k_ratio` salient image KV slices into `past_key_values`,
        preserving causal positional ordering ahead of any newly decoded tokens.
        """
        if self._offloaded is None:
            return past_key_values, 0

        kind, ks, vs = self._extract_layers(past_key_values)
        off = self._offloaded
        n_img = len(off.original_image_indices)
        k_keep = max(1, min(n_img, int(np.ceil(n_img * top_k_ratio))))

        if k_keep >= n_img:
            sel = list(range(n_img))
        else:
            top_idx = np.argpartition(off.saliency, -k_keep)[-k_keep:]
            sel = sorted(int(i) for i in top_idx)

        # Account for any tokens appended during decode after eviction
        cur_seq_len = _seq_len(ks[0], self.seq_dim)
        extra_decode = cur_seq_len - len(self._active_orig_indices)
        active_positions = list(self._active_orig_indices) + [
            self._full_prefill_tokens + i for i in range(max(0, extra_decode))
        ]
        restored_positions = [off.original_image_indices[i] for i in sel]
        merged_positions = restored_positions + active_positions
        order = [int(i) for i in np.argsort(merged_positions, kind="stable")]

        new_ks: List[Any] = []
        new_vs: List[Any] = []
        for l_idx, (k_cur, v_cur) in enumerate(zip(ks, vs)):
            k_res = _restore_to_device(_slice_seq(off.keys[l_idx], sel, self.seq_dim), k_cur)
            v_res = _restore_to_device(_slice_seq(off.values[l_idx], sel, self.seq_dim), v_cur)
            k_cat = _concat_seq([k_res, k_cur], self.seq_dim)
            v_cat = _concat_seq([v_res, v_cur], self.seq_dim)
            new_ks.append(_slice_seq(k_cat, order, self.seq_dim))
            new_vs.append(_slice_seq(v_cat, order, self.seq_dim))

        self._active_orig_indices = [merged_positions[i] for i in order]
        self._offloaded = None

        updated = self._write_back(
            past_key_values, kind, new_ks, new_vs, len(self._active_orig_indices)
        )
        return updated, len(sel)


# ---------------------------------------------------------------------------
# Drop-In HuggingFace Generation Hook (Qwen2.5-VL / InternVL3 / LLaVA)
# ---------------------------------------------------------------------------

class VisualKVGenerateHook:
    """
    Drop-in hook coordinating `VisualTokenSpanLocator`, `HFDynamicCacheAdapter`,
    and `OnsetLockedEntropyController` inside HuggingFace `model.generate()`.

    Typical HuggingFace usage (when `torch` and `transformers` are installed):
      >>> hook = VisualKVGenerateHook(model_family="qwen2.5-vl")
      >>> # After prefill step:
      >>> past_kv, prefill_info = hook.on_prefill_complete(input_ids, past_kv, logits[:, -1, :])
      >>> # During decode loop:
      >>> past_kv, step_info = hook.on_decode_step(step, next_logits, past_kv)
    """

    def __init__(
        self,
        model_family: str = "qwen2.5-vl",
        delta_h_threshold: float = 0.35,
        rel_delta_threshold: float = 0.35,
        rehydrate_top_k_ratio: float = 0.25,
        block_question_first_eviction: bool = True,
    ) -> None:
        self.locator = VisualTokenSpanLocator(model_family=model_family)
        self.adapter = HFDynamicCacheAdapter(seq_dim=self.locator.spec.kv_seq_dim)
        self.controller = OnsetLockedEntropyController(
            delta_h_threshold=delta_h_threshold,
            rel_delta_threshold=rel_delta_threshold,
        )
        self.rehydrate_top_k_ratio = float(rehydrate_top_k_ratio)
        self.block_question_first_eviction = bool(block_question_first_eviction)
        self.last_span: Optional[VisualTokenSpan] = None
        self.eviction_skipped_question_first: bool = False
        self.events: List[Dict[str, Any]] = []

    def on_prefill_complete(
        self,
        input_ids: Any,
        past_key_values: Any,
        prefill_next_logits: Any,
        saliency_scores: Optional[Sequence[float]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Inspect prompt layout, anchor baseline entropy from sighted prefill logits,
        and evict visual KV entries (unless blocked by the Question-First guard).
        """
        span = self.locator.locate(input_ids)
        self.last_span = span

        logits_1d = _to_numpy_1d(prefill_next_logits).astype(np.float64)
        h_base = shannon_entropy(softmax(logits_1d))
        self.controller.anchor_baseline(h_base)

        if span.is_question_first and self.block_question_first_eviction:
            self.eviction_skipped_question_first = True
            info = {
                "model_family": span.model_family,
                "action": "eviction_skipped_question_first_guard",
                "is_question_first": True,
                "baseline_entropy": h_base,
                "evicted_tokens": 0,
                "byte_savings_pct": 0.0,
            }
            self.events.append(info)
            return past_key_values, info

        self.eviction_skipped_question_first = False
        updated_kv, mem_info = self.adapter.evict_image_tokens(
            past_key_values, span, saliency_scores=saliency_scores
        )
        info = {
            "model_family": span.model_family,
            "action": "evicted_image_kv",
            "is_question_first": span.is_question_first,
            "baseline_entropy": h_base,
            **mem_info,
        }
        self.events.append(info)
        return updated_kv, info

    def on_decode_step(
        self,
        step: int,
        next_token_logits: Any,
        past_key_values: Any,
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Monitor decode-step Shannon entropy; if `Delta_H > threshold`, raise
        hallucination warning and selectively re-hydrate image KV slices.
        """
        logits_1d = _to_numpy_1d(next_token_logits).astype(np.float64)
        h_cur = shannon_entropy(softmax(logits_1d))
        decision = self.controller.observe(step=step, current_entropy=h_cur)

        rehydrated_count = 0
        updated_kv = past_key_values
        if decision.should_rehydrate and self.adapter.has_offloaded:
            updated_kv, rehydrated_count = self.adapter.rehydrate_image_tokens(
                past_key_values, top_k_ratio=self.rehydrate_top_k_ratio
            )

        info = {
            "step": step,
            "entropy": h_cur,
            "delta_h": decision.delta_h,
            "rel_delta_h": decision.rel_delta_h,
            "rehydrated": rehydrated_count > 0,
            "rehydrated_tokens": rehydrated_count,
            "hallucination_warning": decision.hallucination_warning,
            "reason": decision.reason,
        }
        self.events.append(info)
        return updated_kv, info

    def make_forward_hook(
        self,
        get_input_ids: Callable[[], Any],
    ) -> Callable[[Any, Tuple[Any, ...], Any], Any]:
        """
        Return a standard PyTorch `register_forward_hook(module, inputs, output)`
        callback that automatically runs `on_prefill_complete` on the first pass
        and `on_decode_step` on subsequent cached decode steps.
        """
        state = {"step": 0, "prefilled": False}

        def _hook(_module: Any, _inputs: Tuple[Any, ...], output: Any) -> Any:
            logits = getattr(output, "logits", None)
            pkv = getattr(output, "past_key_values", None)
            if logits is None or pkv is None:
                return output
            last_logits = logits[0, -1, :] if len(logits.shape) == 3 else logits[-1]
            if not state["prefilled"]:
                state["prefilled"] = True
                new_pkv, _ = self.on_prefill_complete(get_input_ids(), pkv, last_logits)
            else:
                state["step"] += 1
                new_pkv, _ = self.on_decode_step(state["step"], last_logits, pkv)
            if hasattr(output, "past_key_values"):
                output.past_key_values = new_pkv
            return output

        return _hook
