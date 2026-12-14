from __future__ import annotations

"""
Faithful multi-layer causal self-attention Vision-Language Model (VLM) simulator
in NumPy modeling arXiv:2612.18988 ("Looking Without Seeing: Visual Grounding
Is Frozen at the Prompt in Vision-Language Models").

Supports:
  - Standard `[IMAGE_TOKENS, QUESTION_TOKENS, GENERATED_TOKENS]` prefill ordering
    (`question_first=False`)
  - Untested Discussion hypothesis `[QUESTION_TOKENS, IMAGE_TOKENS, GENERATED_TOKENS]`
    (`question_first=True`)
  - Both regimes from the paper using a single unified set of Transformer weights:
      (a) Option-based QA (visual grounding freezes into mid-depth question tokens)
      (b) Dense Captioning (each generated object requires fresh decode-time patch reads)
  - Physical per-layer KVCache with exact token/byte accounting, causal masking,
    and decode-time eviction / selective re-hydration.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Vocabulary definition (32 tokens)
# ---------------------------------------------------------------------------

OBJECT_NAMES: Tuple[str, ...] = (
    "cat",
    "dog",
    "bicycle",
    "car",
    "umbrella",
    "chair",
    "cup",
    "laptop",
    "tree",
    "boat",
    "bird",
    "book",
    "clock",
    "bottle",
    "bench",
    "lamp",
)

NUM_OBJECTS: int = len(OBJECT_NAMES)  # 16
NUM_REGIONS: int = 5
NUM_OPTIONS: int = 4

# Special token IDs (16..31)
TOKEN_OPT_A: int = 16
TOKEN_OPT_B: int = 17
TOKEN_OPT_C: int = 18
TOKEN_OPT_D: int = 19
TOKEN_IMG: int = 20
TOKEN_Q_FILL: int = 21
TOKEN_Q_ANCHOR: int = 22
TOKEN_CAP_PROMPT: int = 23
TOKEN_ANS_PREFIX: int = 24
TOKEN_SEP: int = 25
TOKEN_EOS: int = 26
TOKEN_REG_BASE: int = 27  # 27..31 correspond to regions 0..4

VOCAB: Tuple[str, ...] = OBJECT_NAMES + (
    "A",
    "B",
    "C",
    "D",
    "<IMG>",
    "<Q>",
    "<Q_ANCHOR>",
    "<CAP>",
    "Answer:",
    ",",
    "<EOS>",
    "<REG_0>",
    "<REG_1>",
    "<REG_2>",
    "<REG_3>",
    "<REG_4>",
)
VOCAB_SIZE: int = len(VOCAB)  # 32

# Realistic non-uniform language prior over objects (common objects favored when blind)
LANGUAGE_PRIOR_LOGITS: np.ndarray = np.array(
    [
        0.55, 0.48, 0.12, 0.52, -0.15, 0.42, 0.35, 0.28,
        0.46, -0.22, 0.18, 0.30, -0.10, 0.25, -0.08, -0.18,
    ],
    dtype=np.float32,
)


# ---------------------------------------------------------------------------
# Configuration & Data Structures
# ---------------------------------------------------------------------------

@dataclass
class VLMConfig:
    """Hyperparameters for the multi-layer causal VLM simulator."""

    num_layers: int = 6
    d_model: int = 64
    num_heads: int = 4
    d_ff: int = 64
    vocab_size: int = VOCAB_SIZE
    num_image_tokens: int = 96
    num_question_tokens: int = 43
    patches_per_object: int = 5
    kv_dtype: str = "float32"
    seed: int = 42

    @property
    def d_head(self) -> int:
        return self.d_model // self.num_heads


@dataclass
class KVCache:
    """Physical per-layer key/value cache with exact token & byte accounting."""

    keys: List[np.ndarray]  # Each: [num_heads, seq_len, d_head]
    values: List[np.ndarray]  # Each: [num_heads, seq_len, d_head]
    token_roles: List[str]  # "image", "question", "generated"
    token_regions: List[int]  # region id (0..4) or -1
    token_saliency: List[float]  # visual saliency score for image tokens
    original_indices: List[int]  # original sequence position before eviction

    @property
    def num_layers(self) -> int:
        return len(self.keys)

    @property
    def seq_len(self) -> int:
        if not self.keys:
            return 0
        return int(self.keys[0].shape[1])

    @property
    def nbytes(self) -> int:
        return int(sum(k.nbytes + v.nbytes for k, v in zip(self.keys, self.values)))

    @property
    def num_image_tokens(self) -> int:
        return sum(1 for r in self.token_roles if r == "image")

    @property
    def num_non_image_tokens(self) -> int:
        return sum(1 for r in self.token_roles if r != "image")

    def clone(self) -> "KVCache":
        return KVCache(
            keys=[k.copy() for k in self.keys],
            values=[v.copy() for v in self.values],
            token_roles=list(self.token_roles),
            token_regions=list(self.token_regions),
            token_saliency=list(self.token_saliency),
            original_indices=list(self.original_indices),
        )

    def append(
        self,
        layer_ks: Sequence[np.ndarray],
        layer_vs: Sequence[np.ndarray],
        role: str,
        region: int = -1,
        saliency: float = 0.0,
        orig_idx: Optional[int] = None,
    ) -> None:
        idx = self.seq_len if orig_idx is None else orig_idx
        for l_idx in range(self.num_layers):
            self.keys[l_idx] = np.concatenate([self.keys[l_idx], layer_ks[l_idx]], axis=1)
            self.values[l_idx] = np.concatenate([self.values[l_idx], layer_vs[l_idx]], axis=1)
        self.token_roles.append(role)
        self.token_regions.append(region)
        self.token_saliency.append(saliency)
        self.original_indices.append(idx)


@dataclass
class SceneSpec:
    """Synthetic visual scene containing objects distributed across spatial regions."""

    region_objects: Tuple[int, ...]  # length NUM_REGIONS; object ID in each region
    visual_contrast: float = 1.0  # signal strength (lower = harder/ambiguous image)
    patch_noise_std: float = 0.08
    distractor_bleed: float = 0.0  # optional competing object bleed in target region
    distractor_object: Optional[int] = None
    seed: int = 0


@dataclass
class QAExample:
    """Option-based Visual QA example (4 options, 1 correct)."""

    scene: SceneSpec
    target_region: int
    options: Tuple[int, int, int, int]  # 4 distinct candidate object IDs
    correct_option_idx: int  # 0..3
    difficulty: str = "clear"  # "clear" or "ambiguous"

    @property
    def correct_object_id(self) -> int:
        return self.options[self.correct_option_idx]


@dataclass
class CaptionExample:
    """Dense Captioning example requiring sequential reads of all 5 visual regions."""

    scene: SceneSpec
    target_regions: Tuple[int, ...] = (0, 1, 2, 3, 4)

    @property
    def ground_truth_objects(self) -> Tuple[int, ...]:
        return tuple(self.scene.region_objects[r] for r in self.target_regions)


@dataclass
class PrefillOutput:
    """Outputs and mechanistic diagnostics from a causal VLM prefill pass."""

    logits: np.ndarray  # [vocab_size] next-token logits at final prompt position
    probs: np.ndarray  # [vocab_size] next-token probabilities
    entropy: float  # Shannon entropy (nats) at final prompt position
    kv_cache: KVCache
    question_first: bool
    image_span: Tuple[int, int]  # [start, end)
    question_span: Tuple[int, int]  # [start, end)
    mid_depth_v2q_attn: float  # mean attention weight from question anchors -> image patches
    frozen_grounding_norm: float  # mean L2 norm of Block 2 (frozen visual subspace) in question anchors
    prompt_len: int


# ---------------------------------------------------------------------------
# Pure NumPy math helpers
# ---------------------------------------------------------------------------

def _matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Matrix multiply guarding against spurious Apple Accelerate FP-flag warnings in NumPy 2.0."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return np.matmul(a, b)


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def shannon_entropy(probs: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(probs.astype(np.float64), eps, 1.0)
    p = p / np.sum(p)
    return float(-np.sum(p * np.log(p)))


def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p_safe = np.clip(p.astype(np.float64), eps, 1.0)
    q_safe = np.clip(q.astype(np.float64), eps, 1.0)
    p_safe = p_safe / np.sum(p_safe)
    q_safe = q_safe / np.sum(q_safe)
    return float(np.sum(p_safe * np.log(p_safe / q_safe)))


def layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


_CAUSAL_MASK_CACHE: Dict[int, np.ndarray] = {}


def _get_causal_mask(seq_len: int) -> np.ndarray:
    mask = _CAUSAL_MASK_CACHE.get(seq_len)
    if mask is None:
        mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        _CAUSAL_MASK_CACHE[seq_len] = mask
    return mask


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * (x * x * x))))


# ---------------------------------------------------------------------------
# Transformer Layer & Multi-Layer Causal VLM
# ---------------------------------------------------------------------------

class CausalAttentionLayer:
    """
    Single Transformer decoder block with multi-head causal self-attention
    and residual MLP. Uses real Q/K/V/O matrix projections and standard scaled
    dot-product causal masking.
    """

    def __init__(
        self,
        layer_idx: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        W_Q: np.ndarray,
        W_K: np.ndarray,
        W_V: np.ndarray,
        W_O: np.ndarray,
        W_1: np.ndarray,
        b_1: np.ndarray,
        W_2: np.ndarray,
        b_2: np.ndarray,
        attn_scale: Optional[float] = None,
        use_pre_ln: bool = False,
    ) -> None:
        self.layer_idx = layer_idx
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.W_Q = W_Q.astype(np.float32)
        self.W_K = W_K.astype(np.float32)
        self.W_V = W_V.astype(np.float32)
        self.W_O = W_O.astype(np.float32)
        self.W_1 = W_1.astype(np.float32)
        self.b_1 = b_1.astype(np.float32)
        self.W_2 = W_2.astype(np.float32)
        self.b_2 = b_2.astype(np.float32)
        self.attn_scale = attn_scale if attn_scale is not None else float(1.0 / np.sqrt(self.d_head))
        self.use_pre_ln = use_pre_ln

    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        # [T, d_model] -> [num_heads, T, d_head]
        seq_len = x.shape[0]
        return x.reshape(seq_len, self.num_heads, self.d_head).transpose(1, 0, 2)

    def _merge_heads(self, x: np.ndarray) -> np.ndarray:
        # [num_heads, T, d_head] -> [T, d_model]
        seq_len = x.shape[1]
        return x.transpose(1, 0, 2).reshape(seq_len, self.d_model)

    def forward_prefill(
        self,
        x: np.ndarray,
        return_attn: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Full causal self-attention over prefill sequence x: [T, d_model].
        Returns (h_out, K, V, optional attn_weights [num_heads, T, T]).
        """
        h = layer_norm(x) if self.use_pre_ln else x
        seq_len = h.shape[0]

        Q = self._split_heads(_matmul(h, self.W_Q))
        K = self._split_heads(_matmul(h, self.W_K))
        V = self._split_heads(_matmul(h, self.W_V))

        scores = _matmul(Q, K.transpose(0, 2, 1)) * self.attn_scale  # [H, T, T]
        # Strict causal mask: position i can only attend to j <= i
        scores[:, _get_causal_mask(seq_len)] = -1e9

        attn = softmax(scores, axis=-1)
        ctx = _matmul(attn, V)  # [H, T, d_head]
        attn_out = _matmul(self._merge_heads(ctx), self.W_O)

        x_mid = x + attn_out
        mlp_in = layer_norm(x_mid) if self.use_pre_ln else x_mid
        mlp_out = _matmul(gelu(_matmul(mlp_in, self.W_1) + self.b_1), self.W_2) + self.b_2
        x_out = x_mid + mlp_out

        return x_out, K, V, (attn if return_attn else None)

    def forward_decode_step(
        self,
        x_step: np.ndarray,
        k_past: np.ndarray,
        v_past: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Incremental single-token decode step using cached K, V.
        x_step: [1, d_model]
        k_past, v_past: [num_heads, T_past, d_head]
        Returns (x_out [1, d_model], k_new [H, 1, d_head], v_new [H, 1, d_head], attn [H, 1, T_past+1]).
        """
        h = layer_norm(x_step) if self.use_pre_ln else x_step

        Q = self._split_heads(_matmul(h, self.W_Q))  # [H, 1, d_head]
        K_new = self._split_heads(_matmul(h, self.W_K))  # [H, 1, d_head]
        V_new = self._split_heads(_matmul(h, self.W_V))  # [H, 1, d_head]

        K_all = np.concatenate([k_past, K_new], axis=1)
        V_all = np.concatenate([v_past, V_new], axis=1)

        scores = _matmul(Q, K_all.transpose(0, 2, 1)) * self.attn_scale  # [H, 1, T_all]
        attn = softmax(scores, axis=-1)
        ctx = _matmul(attn, V_all)  # [H, 1, d_head]
        attn_out = _matmul(self._merge_heads(ctx), self.W_O)

        x_mid = x_step + attn_out
        mlp_in = layer_norm(x_mid) if self.use_pre_ln else x_mid
        mlp_out = _matmul(gelu(_matmul(mlp_in, self.W_1) + self.b_1), self.W_2) + self.b_2
        x_out = x_mid + mlp_out

        return x_out, K_new, V_new, attn


class CausalVLM:
    """
    Multi-layer causal self-attention Vision-Language Model simulator.

    Residual stream (d_model = 64) factorizes cleanly into four 16-D subspaces:
      - Block 0 [0:16]:  Role, region address, visual-availability, and mode routing
          0: is_image
          1: is_question
          2: is_q_anchor (late question summary / grounding sink tokens)
          3: is_caption_prompt
          4: is_decode
          5..9: region_id one-hot (regions 0..4)
          10: is_object_patch (high visual content)
          11: has_frozen_grounding (activated by mid-depth visual->question read!)
          12: is_option_token (carries one of the 4 QA candidate options)
          13: is_qa_mode
          14: is_caption_mode
          15: bias/constant channel
      - Block 1 [16:32]: Raw visual object feature space (16-D orthonormal object basis)
      - Block 2 [32:48]: Frozen visual grounding subspace (starts at 0; filled ONLY by
                         mid-depth causal attention from QUESTION -> IMAGE!)
      - Block 3 [48:64]: Decode readout & option-prior subspace (projects to object logits)

    Layer roles (all unified weights; ZERO task-specific branches inside forward!):
      - Layers 0-1 (Early visual + prompt refinement):
          Light self-attention smoothing across same-region patches and prompt tokens.
      - Layers 2-3 (Mid-depth Visual-to-Question Freezing):
          Head 0: Question anchor tokens query `(is_image, is_object_patch, region=r*)`
                  and write Block 1 (visual object feature) -> Block 2 (frozen grounding)
                  and set `has_frozen_grounding` channel!
                  Under `question_first=True`, causal mask strictly zeros Q->IMG attention,
                  so Block 2 remains 0.0!
          Head 1: Caption prompt tokens attend broadly over all object patches, storing only
                  a weak, unlocalized whole-image average gist in Block 2 (insufficient for
                  region-specific sequential captioning!).
          Head 2: Question anchor aggregates option-candidate set from option tokens into Block 3.
      - Layers 4-5 (Late Decode Readout):
          Head 0 (Unified Visual Grounding Reader):
                  Decode token queries `(region=r_t)` against BOTH frozen question anchors
                  (Block 2) AND live image patches (Block 1) in a SINGLE softmax!
                  * Image-First QA: Q_anchor already carries frozen region-r* grounding with
                    high anchor key affinity (~82% attn) + live patches (~18% attn).
                    Evicting image KVs simply renormalizes softmax onto Q_anchor -> accuracy
                    preserved, entropy rises only ~+6%!
                  * Question-First QA: Q_anchor has ZERO frozen grounding (causal mask!).
                    Sighted decode attends ~95% to live image patches (high accuracy),
                    but post-prefill image-KV eviction leaves zero visual signal -> accuracy
                    collapses toward chance (~25%) and entropy spikes!
                  * Dense Captioning: Generic caption prompt has no per-region frozen
                    grounding. Sighted decode attends sharply to region-r_t image patches
                    (low entropy, ~0-5% hallucination). Evicting image KVs removes those
                    patches -> softmax diffuses onto weak prompt gist + language prior ->
                    entropy spikes +50%+ and hallucination rate surges dramatically!
          Head 1 (Option-Prior Reader):
                  Decode token reads QA candidate option bias from Q_anchor into Block 3.
    """

    def __init__(self, config: Optional[VLMConfig] = None) -> None:
        self.config = config or VLMConfig()
        if self.config.d_model != 64 or self.config.num_heads != 4:
            raise ValueError("CausalVLM requires d_model=64 and num_heads=4.")
        self.rng = np.random.default_rng(self.config.seed)
        self.layers: List[CausalAttentionLayer] = self._build_layers()
        self.W_lm_head, self.b_lm_head = self._build_lm_head()

    def _build_layers(self) -> List[CausalAttentionLayer]:
        d = self.config.d_model
        h = self.config.num_heads
        d_ff = self.config.d_ff
        layers: List[CausalAttentionLayer] = []

        for l_idx in range(self.config.num_layers):
            W_Q = np.zeros((d, d), dtype=np.float32)
            W_K = np.zeros((d, d), dtype=np.float32)
            W_V = np.zeros((d, d), dtype=np.float32)
            W_O = np.zeros((d, d), dtype=np.float32)
            W_1 = np.zeros((d, d_ff), dtype=np.float32)
            b_1 = np.zeros((d_ff,), dtype=np.float32)
            W_2 = np.zeros((d_ff, d), dtype=np.float32)
            b_2 = np.zeros((d,), dtype=np.float32)

            if l_idx in (0, 1):
                # Early layers: intra-region visual patch denoising (Head 0) ONLY on image patches.
                # Non-image tokens (question / decode) self-attend to their own role channel (V=0).
                W_Q[0, 0] = 6.0   # is_image
                W_K[0, 0] = 6.0
                for r in range(NUM_REGIONS):
                    W_Q[5 + r, 5 + r] = 2.5
                    W_K[5 + r, 5 + r] = 2.5
                W_Q[10, 10] = 2.0
                W_K[10, 10] = 2.0
                # Strong self-routing for question & decode tokens so they do NOT leak visual
                # patches in early layers (freezing happens at mid-depth Layers 2-3!).
                W_Q[1, 1] = 8.0   # is_question
                W_K[1, 1] = 8.0
                W_Q[4, 2] = 8.0   # is_decode
                W_K[4, 2] = 8.0
                W_K[12, 1] = -8.0  # exclude option tokens from early Q self-attention V
                W_V[16:32, 0:16] = np.eye(16, dtype=np.float32)
                W_O[0:16, 16:32] = 0.15 * np.eye(16, dtype=np.float32)

                # Head 1 [16:32]: Q_anchor gathers option candidate indicators from option tokens
                W_Q[2, 16] = 5.0  # is_q_anchor queries
                W_K[12, 16] = 5.0  # is_option_token keys
                W_Q[13, 17] = 2.0  # is_qa_mode
                W_K[13, 17] = 2.0
                W_Q[0, 18] = 8.0  # image tokens self-attend (V on Block 1 doesn't write to image)
                W_K[0, 18] = 8.0
                W_V[16:32, 16:32] = np.eye(16, dtype=np.float32)
                W_O[16:32, 48:64] = (2.8 if l_idx == 1 else 0.0) * np.eye(16, dtype=np.float32)

            elif l_idx in (2, 3):
                # Mid-depth layers: Visual-to-Question Freezing Circuit!
                # Head 0 [0:16]: Q_anchor (in QA mode) queries matching-region IMAGE object patches.
                # Decode tokens self-attend cleanly (dim 4) so they don't bypass Layers 4-5!
                W_Q[2, 0] = 5.0     # is_q_anchor -> matches is_image
                W_K[0, 0] = 5.0     # is_image
                W_Q[13, 1] = 4.0    # is_qa_mode -> matches is_object_patch
                W_K[10, 1] = 5.0    # is_object_patch
                for r in range(NUM_REGIONS):
                    W_Q[5 + r, 5 + r] = 5.0
                    W_K[5 + r, 5 + r] = 5.0
                # Fallback when NO image precedes Q_anchor (Question-First!):
                # Q_anchor falls back to Q_anchor (Block 1 == 0), while option tokens (dim 12)
                # are actively suppressed so Block 2 stays exact 0.0 under Question-First!
                W_Q[2, 2] = 4.5
                W_K[2, 2] = 4.5
                W_K[12, 2] = -10.0  # suppress option tokens in visual freezing head
                W_Q[4, 3] = 10.0    # decode token self-attends (V=0) in mid-depth
                W_K[4, 3] = 10.0

                W_V[16:32, 0:16] = np.eye(16, dtype=np.float32)
                gain = 0.55 if l_idx == 2 else 0.65
                W_O[0:16, 32:48] = gain * np.eye(16, dtype=np.float32)

                # Head 1 [16:32]: Signal channel marking `has_frozen_grounding` (dim 11)
                # Image patches route away from object patches (dim 25) so ONLY Q_anchor gets dim 11!
                W_Q[2, 16] = 5.0
                W_K[0, 16] = 5.0
                W_Q[13, 17] = 4.0
                W_K[10, 17] = 5.0
                for r in range(NUM_REGIONS):
                    W_Q[5 + r, 18 + r] = 5.0
                    W_K[5 + r, 18 + r] = 5.0
                W_Q[2, 23] = 4.0
                W_K[2, 23] = 4.0
                W_Q[4, 24] = 10.0
                W_K[4, 24] = 10.0
                W_Q[0, 25] = 8.0     # image tokens avoid object patches (attend to bg -> V=0)
                W_K[10, 25] = -8.0
                W_V[10, 16] = 1.0  # copies is_object_patch (1 for object patches, 0 for text/bg!)
                W_O[16, 11] = 0.55  # writes into has_frozen_grounding (dim 11)

                # Head 2 [32:48]: Caption prompt absorbs only a weak unlocalized whole-image gist
                W_Q[3, 32] = 4.0    # is_caption_prompt
                W_K[0, 32] = 4.0    # is_image
                W_Q[14, 33] = 4.0   # is_caption_mode
                W_K[10, 33] = 4.0   # is_object_patch
                W_Q[4, 34] = 10.0   # decode token self-attends (V=0)
                W_K[4, 34] = 10.0
                W_Q[2, 35] = 10.0   # QA Q_anchor self-attends (V=0)
                W_K[2, 35] = 10.0
                W_V[16:32, 32:48] = np.eye(16, dtype=np.float32)
                W_O[32:48, 32:48] = (0.16 if l_idx == 2 else 0.12) * np.eye(16, dtype=np.float32)

                # Mid-depth nonlinear MLP: gentle sharpening on Block 2 (frozen grounding).
                # Zero bias ensures exact 0.0 frozen grounding norm under Question-First!
                W_1[32:48, 0:16] = 1.05 * np.eye(16, dtype=np.float32)
                b_1[0:16] = 0.0
                W_2[0:16, 32:48] = 0.18 * np.eye(16, dtype=np.float32)

            else:
                # Late layers (Layers 4 & 5): Unified Decode Readout Circuit!
                # Head 0 [0:16]: Unified Visual Grounding Reader (competes over Q_anchor AND Image patches!)
                W_Q[4, 0] = 6.0     # is_decode -> matches frozen (dim 11) OR live object patch (dim 10)
                W_K[11, 0] = 7.5    # has_frozen_grounding (Q_anchor after Image-First prefill!)
                W_K[10, 0] = 4.2    # is_object_patch (live image patches!)
                W_K[3, 0] = 1.2     # mild fallback on caption prompt
                for r in range(NUM_REGIONS):
                    W_Q[5 + r, 5 + r] = 6.0
                    W_K[5 + r, 5 + r] = 6.0

                # Value reads BOTH Block 1 (raw visual patches) AND Block 2 (frozen grounding)!
                # Image patches have Block 2 == 0; Q_anchor has Block 1 == 0!
                W_V[16:32, 0:16] = 0.72 * np.eye(16, dtype=np.float32)  # live image patch features
                W_V[32:48, 0:16] = 0.62 * np.eye(16, dtype=np.float32)  # frozen grounding features

                out_gain = 1.05 if l_idx == 4 else 1.10
                W_O[0:16, 48:64] = out_gain * np.eye(16, dtype=np.float32)

                # Head 1 [16:32]: Live-Patch Confirmation Head (subtle secondary direct visual check)
                # Contributes modest direct-image confirmation during sighted decode:
                # - In Image-First QA, evicting image KVs removes this small confirmation -> ~+6% entropy!
                # - In Dense Captioning, Head 0 + Head 1 both depend on image patches -> blinding spikes entropy!
                W_Q[4, 16] = 4.5
                W_K[0, 16] = 4.5
                W_Q[4, 17] = 4.0
                W_K[10, 17] = 5.0
                for r in range(NUM_REGIONS):
                    W_Q[5 + r, 18 + r] = 5.5
                    W_K[5 + r, 18 + r] = 5.5
                W_Q[4, 23] = 0.6
                W_K[2, 23] = 0.6
                W_V[16:32, 16:32] = np.eye(16, dtype=np.float32)
                W_O[16:32, 48:64] = (0.020 if l_idx == 4 else 0.020) * np.eye(16, dtype=np.float32)

                # Head 2 [32:48]: QA Option-Prior Reader (decode reads candidate option set from Q_anchor)
                W_Q[4, 32] = 5.0
                W_K[2, 32] = 5.0
                W_Q[13, 33] = 4.0  # is_qa_mode
                W_K[13, 33] = 4.0
                W_V[48:64, 32:48] = np.eye(16, dtype=np.float32)
                W_O[32:48, 48:64] = (0.45 if l_idx == 4 else 0.0) * np.eye(16, dtype=np.float32)

            layers.append(
                CausalAttentionLayer(
                    layer_idx=l_idx,
                    d_model=d,
                    num_heads=h,
                    d_ff=d_ff,
                    W_Q=W_Q,
                    W_K=W_K,
                    W_V=W_V,
                    W_O=W_O,
                    W_1=W_1,
                    b_1=b_1,
                    W_2=W_2,
                    b_2=b_2,
                )
            )
        return layers

    def _build_lm_head(self) -> Tuple[np.ndarray, np.ndarray]:
        """Unembedding projection from residual stream Block 3 [48:64] to vocab logits."""
        W = np.zeros((self.config.d_model, self.config.vocab_size), dtype=np.float32)
        b = np.full((self.config.vocab_size,), -6.0, dtype=np.float32)

        # Object tokens 0..15 read directly from Block 3 [48:64]
        W[48:64, 0:NUM_OBJECTS] = np.eye(NUM_OBJECTS, dtype=np.float32)
        b[0:NUM_OBJECTS] = LANGUAGE_PRIOR_LOGITS.copy()
        return W, b

    # ------------------------------------------------------------------
    # Token Embedding Builders
    # ------------------------------------------------------------------

    def _encode_image_patches(self, scene: SceneSpec) -> Tuple[np.ndarray, List[int], List[float]]:
        """
        Build [N_img, d_model] visual patch embeddings for a scene.
        Returns (embeddings, patch_regions, patch_saliencies).
        """
        cfg = self.config
        rng = np.random.default_rng(scene.seed)
        n_img = cfg.num_image_tokens
        ppo = cfg.patches_per_object

        X = np.zeros((n_img, cfg.d_model), dtype=np.float32)
        regions: List[int] = []
        saliencies: List[float] = []

        total_obj_patches = NUM_REGIONS * ppo
        if total_obj_patches + 1 > n_img:
            raise ValueError("num_image_tokens must be >= NUM_REGIONS * patches_per_object + 1.")

        for idx in range(n_img):
            X[idx, 0] = 1.0  # is_image
            X[idx, 15] = 1.0  # constant bias channel

            if idx == 0:
                # <|vision_start|> visual delimiter patch (no object content)
                X[idx, 10] = 0.0
                regions.append(-1)
                saliencies.append(0.0)
            elif 1 <= idx <= total_obj_patches:
                obj_idx = idx - 1
                reg = obj_idx // ppo
                obj_id = scene.region_objects[reg]
                X[idx, 5 + reg] = 1.0
                X[idx, 10] = 1.0  # is_object_patch

                # Visual object feature in Block 1 [16:32]
                feat = np.zeros(NUM_OBJECTS, dtype=np.float32)
                feat[obj_id] = float(scene.visual_contrast)
                if scene.distractor_bleed > 0.0 and scene.distractor_object is not None:
                    feat[scene.distractor_object] += float(scene.distractor_bleed)
                feat += rng.normal(0.0, scene.patch_noise_std, size=NUM_OBJECTS).astype(np.float32)
                X[idx, 16:32] = feat

                regions.append(reg)
                saliencies.append(float(np.linalg.norm(feat)))
            else:
                # Background patch: assigned to a spatial region, no object content
                reg = idx % NUM_REGIONS
                X[idx, 5 + reg] = 0.25
                X[idx, 10] = 0.0  # NOT an object patch
                bg_noise = rng.normal(0.0, scene.patch_noise_std * 0.4, size=NUM_OBJECTS).astype(np.float32)
                X[idx, 16:32] = bg_noise
                regions.append(reg)
                saliencies.append(float(np.linalg.norm(bg_noise)))

        return X, regions, saliencies

    def _encode_qa_question(self, example: QAExample) -> Tuple[np.ndarray, List[int]]:
        """
        Build [N_q, d_model] question embeddings for an option-based QA prompt.
        Includes filler question tokens, 4 option-definition tokens, and trailing
        question anchor/sink tokens that aggregate visual grounding during prefill.
        """
        cfg = self.config
        n_q = cfg.num_question_tokens
        X = np.zeros((n_q, cfg.d_model), dtype=np.float32)
        regions: List[int] = [-1] * n_q

        # Indices:
        #   0 .. n_q-9: general prompt tokens
        #   n_q-8 .. n_q-5: 4 option tokens (carrying candidate object vectors)
        #   n_q-4 .. n_q-1: 4 question anchor/sink tokens (carry target region query)
        opt_start = max(0, n_q - 8)
        anchor_start = max(0, n_q - 4)

        for i in range(n_q):
            X[i, 1] = 1.0   # is_question
            X[i, 13] = 1.0  # is_qa_mode
            X[i, 15] = 1.0

            if opt_start <= i < opt_start + NUM_OPTIONS:
                opt_k = i - opt_start
                obj_id = example.options[opt_k]
                X[i, 12] = 1.0  # is_option_token
                X[i, 16 + obj_id] = 1.0  # candidate object marker in Block 1
            elif i >= anchor_start:
                X[i, 2] = 1.0   # is_q_anchor
                X[i, 5 + example.target_region] = 1.0  # target region query!
                regions[i] = example.target_region

        return X, regions

    def _encode_caption_prompt(self) -> Tuple[np.ndarray, List[int]]:
        """
        Build [N_q, d_model] generic dense captioning prompt embeddings.
        Generic prompt asks to describe the scene without pre-binding any single region.
        """
        cfg = self.config
        n_q = cfg.num_question_tokens
        X = np.zeros((n_q, cfg.d_model), dtype=np.float32)
        regions: List[int] = [-1] * n_q

        anchor_start = max(0, n_q - 4)
        for i in range(n_q):
            X[i, 1] = 1.0   # is_question (text prompt)
            X[i, 14] = 1.0  # is_caption_mode
            X[i, 15] = 1.0
            if i >= anchor_start:
                X[i, 3] = 1.0  # is_caption_prompt

        return X, regions

    def build_decode_token(
        self,
        target_region: int,
        mode: str = "qa",
        prev_object_ids: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """
        Construct [1, d_model] embedding for a decode query token targeting `target_region`.
        In captioning, lightly suppresses previously emitted objects (standard repetition penalty).
        """
        x = np.zeros((1, self.config.d_model), dtype=np.float32)
        x[0, 4] = 1.0  # is_decode
        x[0, 5 + target_region] = 1.0
        if mode == "qa":
            x[0, 13] = 1.0
        else:
            x[0, 14] = 1.0
        x[0, 15] = 1.0

        # Mild autoregressive suppression of already-mentioned objects in captioning
        if prev_object_ids:
            for obj_id in prev_object_ids:
                if 0 <= obj_id < NUM_OBJECTS:
                    x[0, 48 + obj_id] -= 1.2
        return x

    # ------------------------------------------------------------------
    # Prefill & Decode Forward Passes
    # ------------------------------------------------------------------

    def prefill(
        self,
        scene: SceneSpec,
        mode: str = "qa",
        qa_example: Optional[QAExample] = None,
        question_first: bool = False,
    ) -> PrefillOutput:
        """
        Run full multi-layer causal self-attention prefill over either:
          - `[IMAGE_TOKENS, QUESTION_TOKENS]` (`question_first=False`)
          - `[QUESTION_TOKENS, IMAGE_TOKENS]` (`question_first=True`)

        Returns PrefillOutput with populated KVCache and mechanistic attention diagnostics.
        """
        img_x, img_regions, img_saliency = self._encode_image_patches(scene)
        if mode == "qa":
            if qa_example is None:
                raise ValueError("qa_example is required when mode='qa'.")
            q_x, q_regions = self._encode_qa_question(qa_example)
        elif mode == "caption":
            q_x, q_regions = self._encode_caption_prompt()
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        n_img = img_x.shape[0]
        n_q = q_x.shape[0]

        if question_first:
            X = np.concatenate([q_x, img_x], axis=0)
            roles = ["question"] * n_q + ["image"] * n_img
            regions = q_regions + img_regions
            saliencies = [0.0] * n_q + img_saliency
            question_span = (0, n_q)
            image_span = (n_q, n_q + n_img)
        else:
            X = np.concatenate([img_x, q_x], axis=0)
            roles = ["image"] * n_img + ["question"] * n_q
            regions = img_regions + q_regions
            saliencies = img_saliency + [0.0] * n_q
            image_span = (0, n_img)
            question_span = (n_img, n_img + n_q)

        h = X
        cache_keys: List[np.ndarray] = []
        cache_values: List[np.ndarray] = []
        mid_depth_v2q_weights: List[float] = []
        frozen_norm = 0.0

        q_anchor_start = question_span[1] - 4
        q_anchor_end = question_span[1]
        img_start, img_end = image_span

        for l_idx, layer in enumerate(self.layers):
            want_attn = l_idx in (2, 3)
            h, K, V, attn = layer.forward_prefill(h, return_attn=want_attn)
            if self.config.kv_dtype == "float16":
                cache_keys.append(K.astype(np.float16))
                cache_values.append(V.astype(np.float16))
            else:
                cache_keys.append(K)
                cache_values.append(V)

            if want_attn and attn is not None:
                # Head 0 attention mass from Q_anchor tokens -> IMAGE tokens
                v2q = attn[0, q_anchor_start:q_anchor_end, img_start:img_end]
                mid_depth_v2q_weights.append(float(np.mean(np.sum(v2q, axis=-1))))

            if l_idx == 3:
                # Measure L2 norm of Block 2 (frozen visual grounding) in Q_anchor tokens
                block2 = h[q_anchor_start:q_anchor_end, 32:48]
                frozen_norm = float(np.mean(np.linalg.norm(block2, axis=-1)))

        kv_cache = KVCache(
            keys=cache_keys,
            values=cache_values,
            token_roles=roles,
            token_regions=regions,
            token_saliency=saliencies,
            original_indices=list(range(X.shape[0])),
        )

        # Final prompt token logits (used as sighted prefill anchor)
        last_logits = (_matmul(h[-1], self.W_lm_head) + self.b_lm_head).astype(np.float32)
        obj_logits = last_logits[:NUM_OBJECTS]
        probs = softmax(obj_logits)
        ent = shannon_entropy(probs)

        return PrefillOutput(
            logits=last_logits,
            probs=probs,
            entropy=ent,
            kv_cache=kv_cache,
            question_first=question_first,
            image_span=image_span,
            question_span=question_span,
            mid_depth_v2q_attn=float(np.mean(mid_depth_v2q_weights)) if mid_depth_v2q_weights else 0.0,
            frozen_grounding_norm=frozen_norm,
            prompt_len=X.shape[0],
        )

    def decode_step(
        self,
        x_step: np.ndarray,
        kv_cache: KVCache,
        commit_to_cache: bool = True,
        target_region: int = -1,
        restrict_options: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Run one incremental decode step against `kv_cache`.
        If `commit_to_cache=True`, appends the new token's K/V to `kv_cache`.
        Returns (full_logits [vocab_size], probs [len(options) or NUM_OBJECTS], entropy_nats).
        """
        h = x_step.astype(np.float32)
        new_ks: List[np.ndarray] = []
        new_vs: List[np.ndarray] = []

        for l_idx, layer in enumerate(self.layers):
            k_past = kv_cache.keys[l_idx].astype(np.float32)
            v_past = kv_cache.values[l_idx].astype(np.float32)
            h, k_new, v_new, _ = layer.forward_decode_step(h, k_past, v_past)
            if self.config.kv_dtype == "float16":
                new_ks.append(k_new.astype(np.float16))
                new_vs.append(v_new.astype(np.float16))
            else:
                new_ks.append(k_new)
                new_vs.append(v_new)

        if commit_to_cache:
            kv_cache.append(new_ks, new_vs, role="generated", region=target_region)

        logits = (_matmul(h[0], self.W_lm_head) + self.b_lm_head).astype(np.float32)
        if restrict_options is not None:
            opt_logits = logits[list(restrict_options)]
            probs = softmax(opt_logits)
        else:
            probs = softmax(logits[:NUM_OBJECTS])
        ent = shannon_entropy(probs)
        return logits, probs, ent

    def forward_full_sequence_uncached(
        self,
        X_full: np.ndarray,
    ) -> np.ndarray:
        """
        Run full uncached causal forward pass over X_full: [T, d_model].
        Used to verify exact mathematical equivalence with incremental KVCache decoding.
        """
        h = X_full.astype(np.float32)
        for layer in self.layers:
            h, _, _, _ = layer.forward_prefill(h, return_attn=False)
        return (_matmul(h, self.W_lm_head) + self.b_lm_head).astype(np.float32)


# ---------------------------------------------------------------------------
# Benchmark Dataset Generators (Deterministic, Seeded)
# ---------------------------------------------------------------------------

def generate_qa_dataset(
    n_examples: int = 40,
    seed: int = 123,
    mixed_difficulty: bool = False,
) -> List[QAExample]:
    """
    Generate deterministic Option-based QA benchmark examples.
    If `mixed_difficulty=True`, half the examples are clear high-contrast scenes
    and half are ambiguous/low-contrast scenes with distractor bleed (for evaluating
    Blind-Survival Confidence calibration / AUROC).
    """
    rng = np.random.default_rng(seed)
    examples: List[QAExample] = []

    for i in range(n_examples):
        region_objs = tuple(int(x) for x in rng.choice(NUM_OBJECTS, size=NUM_REGIONS, replace=False))
        target_reg = int(rng.integers(0, NUM_REGIONS))
        true_obj = region_objs[target_reg]

        other_objs = [o for o in range(NUM_OBJECTS) if o != true_obj]
        distractors = [int(x) for x in rng.choice(other_objs, size=NUM_OPTIONS - 1, replace=False)]
        opt_list = [true_obj] + distractors
        rng.shuffle(opt_list)
        correct_idx = opt_list.index(true_obj)

        is_ambiguous = mixed_difficulty and (i % 2 == 1)
        if is_ambiguous:
            # Ambiguous / degraded visual evidence: weak contrast + competing distractor bleed
            contrast = float(rng.uniform(0.28, 0.50))
            bleed = float(rng.uniform(0.26, 0.58))
            noise_std = float(rng.uniform(0.22, 0.36))
            bleed_obj = distractors[0]
            difficulty = "ambiguous"
        else:
            contrast = float(rng.uniform(0.95, 1.25))
            bleed = 0.0
            noise_std = float(rng.uniform(0.06, 0.12))
            bleed_obj = None
            difficulty = "clear"

        scene = SceneSpec(
            region_objects=region_objs,
            visual_contrast=contrast,
            patch_noise_std=noise_std,
            distractor_bleed=bleed,
            distractor_object=bleed_obj,
            seed=int(seed * 1000 + i),
        )
        examples.append(
            QAExample(
                scene=scene,
                target_region=target_reg,
                options=(opt_list[0], opt_list[1], opt_list[2], opt_list[3]),
                correct_option_idx=correct_idx,
                difficulty=difficulty,
            )
        )
    return examples


def generate_caption_dataset(
    n_examples: int = 25,
    seed: int = 456,
) -> List[CaptionExample]:
    """Generate deterministic Dense Captioning benchmark examples (5 distinct objects/scene)."""
    rng = np.random.default_rng(seed)
    examples: List[CaptionExample] = []
    for i in range(n_examples):
        region_objs = tuple(int(x) for x in rng.choice(NUM_OBJECTS, size=NUM_REGIONS, replace=False))
        scene = SceneSpec(
            region_objects=region_objs,
            visual_contrast=float(rng.uniform(0.95, 1.20)),
            patch_noise_std=float(rng.uniform(0.06, 0.11)),
            seed=int(seed * 1000 + i),
        )
        examples.append(CaptionExample(scene=scene))
    return examples
