from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import logsumexp

from birch_tc import AttentionResult, BirchTCIndex


@dataclass
class QuantizedMatrix4Bit:
    """Bit-packed 4-bit asymmetric quantized 2D tensor (two 4-bit ints per uint8 byte)."""

    packed: np.ndarray       # uint8, shape (ceil(n * d / 2),)
    scale: np.ndarray        # float16, shape (d,) for per_channel or (1,) for per_leaf
    zero_point: np.ndarray   # float16, shape (d,) for per_channel or (1,) for per_leaf
    shape: Tuple[int, int]   # (n, d)
    granularity: str         # "per_channel" or "per_leaf"

    @property
    def nbytes(self) -> int:
        """Exact in-memory byte footprint of packed nibbles + FP16 scale & zero-point."""
        return int(self.packed.nbytes + self.scale.nbytes + self.zero_point.nbytes)

    def dequantize(self) -> np.ndarray:
        return dequantize_4bit_asymmetric(self)


def quantize_4bit_asymmetric(
    X: np.ndarray,
    granularity: str = "per_channel",
) -> QuantizedMatrix4Bit:
    """Pack a 2D float matrix into asymmetric 4-bit unsigned integers [0, 15].

    Two 4-bit values are packed into each uint8 byte:
        byte[i] = (q[2*i] & 0x0F) | ((q[2*i + 1] & 0x0F) << 4)
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
    if granularity not in ("per_channel", "per_leaf"):
        raise ValueError(f"granularity must be 'per_channel' or 'per_leaf', got '{granularity}'")

    n, d = arr.shape
    if granularity == "per_channel":
        x_min = arr.min(axis=0)  # (d,)
        x_max = arr.max(axis=0)  # (d,)
    else:
        x_min = np.asarray([arr.min()], dtype=np.float64)
        x_max = np.asarray([arr.max()], dtype=np.float64)

    # Store zero_point and scale in float16, then compute quantization using the exact
    # FP16 parameters so dequantization never suffers unexpected meta-drift.
    zp_f16 = x_min.astype(np.float16)
    zp_f64 = zp_f16.astype(np.float64)

    span = np.maximum(x_max - zp_f64, 0.0)
    raw_scale = np.where(span > 1e-12, span / 15.0, 1.0)
    scale_f16 = raw_scale.astype(np.float16)
    # Guard against float16 underflow to 0 on tiny non-zero spans
    scale_f16 = np.where(scale_f16 == 0, np.float16(1e-4), scale_f16)
    scale_f64 = scale_f16.astype(np.float64)

    if granularity == "per_channel":
        q_float = (arr - zp_f64[None, :]) / scale_f64[None, :]
    else:
        q_float = (arr - zp_f64[0]) / scale_f64[0]

    q_int = np.clip(np.rint(q_float), 0, 15).astype(np.uint8)
    flat = q_int.ravel()
    total = flat.size
    if total % 2 == 1:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)])

    low_nibbles = flat[0::2] & np.uint8(0x0F)
    high_nibbles = (flat[1::2] & np.uint8(0x0F)) << np.uint8(4)
    packed = (low_nibbles | high_nibbles).astype(np.uint8)

    return QuantizedMatrix4Bit(
        packed=packed,
        scale=scale_f16,
        zero_point=zp_f16,
        shape=(n, d),
        granularity=granularity,
    )


def dequantize_4bit_asymmetric(qm: QuantizedMatrix4Bit) -> np.ndarray:
    """Unpack 4-bit nibbles and dequantize to float64 matrix of original shape."""
    n, d = qm.shape
    total = n * d
    packed = qm.packed

    low = packed & np.uint8(0x0F)
    high = (packed >> np.uint8(4)) & np.uint8(0x0F)
    unpacked = np.empty(packed.size * 2, dtype=np.uint8)
    unpacked[0::2] = low
    unpacked[1::2] = high
    q_mat = unpacked[:total].reshape(n, d).astype(np.float64)

    scale = qm.scale.astype(np.float64)
    zp = qm.zero_point.astype(np.float64)
    if qm.granularity == "per_channel":
        return zp[None, :] + q_mat * scale[None, :]
    return zp[0] + q_mat * scale[0]


@dataclass
class QuantizedLeafKV:
    """4-bit quantized K and V payload for a single BIRCH leaf."""

    leaf_id: int
    n: int
    k_quant: QuantizedMatrix4Bit
    v_quant: QuantizedMatrix4Bit

    @property
    def nbytes(self) -> int:
        return self.k_quant.nbytes + self.v_quant.nbytes


class QuantizedBirchTC:
    """BIRCH-TC with 4-Bit Asymmetric Per-Leaf Quantized P2P Storage & Cold-Leaf Offload.

    Closes the Section 7 VRAM gap of BIRCH-TC:
      - Spectral summaries (mu, v_bar, U, lam, W_p2) remain resident in GPU HBM in FP16/FP32
        for fast EVT-MAC routing and far-field (p=0 / p=2) evaluation.
      - Leaf raw K/V blocks are packed in asymmetric 4-bit integers per leaf, cutting
        near-field P2P storage dramatically while preserving near-exact attention fidelity.
      - Tracks leaf P2P hit counts across queries to estimate hot-leaf residency and
        cold-leaf host RAM offload savings.
    """

    def __init__(
        self,
        index: BirchTCIndex,
        granularity: str = "per_channel",
    ) -> None:
        if index.num_leaves == 0:
            raise ValueError("BirchTCIndex must be built before constructing QuantizedBirchTC")
        self.index: BirchTCIndex = index
        self.granularity: str = granularity
        self.quant_leaves: List[QuantizedLeafKV] = []
        self.leaf_p2p_hits: np.ndarray = np.zeros(index.num_leaves, dtype=np.int64)
        self.total_queries: int = 0

        for lid, summary in enumerate(index.leaves):
            K_leaf = index._leaf_K[lid]
            V_leaf = index._leaf_V[lid]
            q_k = quantize_4bit_asymmetric(K_leaf, granularity=granularity)
            q_v = quantize_4bit_asymmetric(V_leaf, granularity=granularity)
            self.quant_leaves.append(
                QuantizedLeafKV(leaf_id=lid, n=summary.n, k_quant=q_k, v_quant=q_v)
            )

    def reset_telemetry(self) -> None:
        self.leaf_p2p_hits[:] = 0
        self.total_queries = 0

    def _quant_p2p_leaf_eval(
        self, Q_tilde: np.ndarray, leaf_id: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Decompress a single 4-bit leaf on-the-fly and evaluate P2P attention."""
        ql = self.quant_leaves[leaf_id]
        K_hat = ql.k_quant.dequantize()
        V_hat = ql.v_quant.dequantize()
        logits = np.dot(Q_tilde, K_hat.T)
        log_z_c = logsumexp(logits, axis=1)
        w_c = np.exp(logits - log_z_c[:, None])
        v_c = np.dot(w_c, V_hat)
        return log_z_c, v_c

    def attend(
        self,
        Q: np.ndarray,
        scale: Optional[float] = None,
        use_outlier_guard: Optional[bool] = None,
    ) -> AttentionResult:
        """Evaluate BIRCH-TC attention using 4-bit quantized P2P blocks for near-field leaves."""
        Q_tilde, squeeze = self.index._prepare_query(Q, scale=scale)
        M = self.index.num_leaves

        routing = self.index.route_evt_mac(Q_tilde, use_outlier_guard=use_outlier_guard)
        p2p_mask = routing.p2p_mask
        p2_mask = routing.p2_mask
        p0_mask = routing.p0_mask

        # Start with monopole p=0 for all leaves
        log_z_0, v_0 = self.index.monopole_m2p(Q_tilde)
        log_z_leaves = log_z_0.copy()
        v_leaves = v_0.copy()

        # Upgrade p=2 leaves using full-precision Stein-tilted quadrupole summaries
        if np.any(p2_mask):
            log_z_2, v_2, _, _ = self.index.quadrupole_m2p(Q_tilde)
            p2_ids = np.flatnonzero(p2_mask)
            log_z_leaves[:, p2_ids] = log_z_2[:, p2_ids]
            v_leaves[:, p2_ids, :] = v_2[:, p2_ids, :]

        # On-the-fly 4-bit dequantization ONLY for P2P leaves
        p2p_ids = np.flatnonzero(p2p_mask)
        for lid in p2p_ids:
            lz_c, v_c = self._quant_p2p_leaf_eval(Q_tilde, int(lid))
            log_z_leaves[:, lid] = lz_c
            v_leaves[:, lid, :] = v_c

        self.leaf_p2p_hits[p2p_ids] += 1
        self.total_queries += 1

        log_z_total = logsumexp(log_z_leaves, axis=1)
        leaf_weights = np.exp(log_z_leaves - log_z_total[:, None])
        output = np.einsum("gm,gmv->gv", leaf_weights, v_leaves)

        p2p_tokens = float(self.index.n_all[p2p_mask].sum()) if p2p_ids.size > 0 else 0.0
        return AttentionResult(
            output=output[0] if squeeze else output,
            log_z=np.asarray(log_z_total[0]) if squeeze else log_z_total,
            leaf_weights=leaf_weights,
            routing=routing,
            p2p_leaf_fraction=float(p2p_ids.shape[0]) / float(M),
            p2p_token_fraction=p2p_tokens / float(self.index.num_tokens),
            p2_leaf_fraction=float(np.sum(p2_mask)) / float(M),
            p0_leaf_fraction=float(np.sum(p0_mask)) / float(M),
            mode="birch_tc_4bit_p2p",
        )

    def summary_nbytes(self, dtype_bytes: int = 2) -> int:
        """Exact VRAM bytes for all P2M leaf summaries (mu, v_bar, U, lam, W_p2, n[, r_max_eff]).

        Defaults to FP16 (2 bytes/element) for GPU summary tensors + 4 bytes for count n.
        Adds 1 float per leaf when use_outlier_guard is enabled.
        """
        M = self.index.num_leaves
        d = self.index.dim
        d_v = self.index.value_dim
        r = self.index.config.rank
        extra_guard_elem = 1 if self.index.config.use_outlier_guard else 0
        per_leaf_elems = d + d_v + (d * r) + r + (d_v * r) + extra_guard_elem
        return int(M * (per_leaf_elems * dtype_bytes + 4))

    def estimate_vram_footprint(
        self,
        hot_fraction: Optional[float] = None,
        summary_dtype_bytes: int = 2,
        pcie_gbps: float = 32.0,
        project_tokens: int = 131072,
    ) -> Dict[str, float]:
        """Compute exact VRAM footprint and Cold-Leaf Offload compression ratios.

        Args:
            hot_fraction: Fraction of leaves whose 4-bit P2P blocks stay resident in GPU VRAM.
                If None, uses the observed fraction of leaves touched by P2P (or 0.25 if no
                queries have been run yet).
            summary_dtype_bytes: Bytes per element for GPU-resident leaf summaries (2=FP16, 4=FP32).
            pcie_gbps: Host-to-device PCIe bandwidth (GB/s) for cold-leaf miss estimation.
            project_tokens: Long-context token length (default 128K) for scaled MB projection.
        """
        N = self.index.num_tokens
        d = self.index.dim
        d_v = self.index.value_dim
        M = self.index.num_leaves

        fp32_kv_bytes = int(N * (d + d_v) * 4)
        fp16_kv_bytes = int(N * (d + d_v) * 2)
        summary_bytes = self.summary_nbytes(dtype_bytes=summary_dtype_bytes)
        quant_kv_bytes = int(sum(ql.nbytes for ql in self.quant_leaves))

        # Section 7 baseline: vanilla BIRCH-TC holds full raw KV + summaries in VRAM (>1x!)
        vanilla_birch_fp32_bytes = fp32_kv_bytes + summary_bytes
        vanilla_birch_fp16_bytes = fp16_kv_bytes + summary_bytes

        # 4-bit P2P all-resident in VRAM (summaries + 4-bit quantized K/V for all leaves)
        quant_all_resident_bytes = quant_kv_bytes + summary_bytes

        # Cold-Leaf Offload: keep all summaries in VRAM + only hot leaves' 4-bit K/V in VRAM
        if hot_fraction is None:
            if self.total_queries > 0:
                observed_hot = float(np.mean(self.leaf_p2p_hits > 0))
                hot_frac = max(min(observed_hot, 1.0), 1.0 / float(M))
            else:
                hot_frac = 0.25
        else:
            hot_frac = float(np.clip(hot_fraction, 0.0, 1.0))

        k_hot = max(1, int(math.ceil(hot_frac * M))) if hot_frac > 0.0 else 0
        # Rank leaves by observed P2P hotness (ties broken by size)
        order = np.argsort(-self.leaf_p2p_hits, kind="stable")
        hot_ids = set(order[:k_hot].tolist())
        hot_quant_bytes = int(sum(ql.nbytes for ql in self.quant_leaves if ql.leaf_id in hot_ids))
        offloaded_bytes = quant_kv_bytes - hot_quant_bytes
        quant_offload_vram_bytes = hot_quant_bytes + summary_bytes

        # Average single-leaf 4-bit PCIe fetch latency (microseconds) on a cold miss
        avg_leaf_quant_bytes = float(quant_kv_bytes) / float(max(M, 1))
        cold_leaf_fetch_us = (avg_leaf_quant_bytes / (pcie_gbps * 1e9)) * 1e6

        # Analytical scaling to long context (e.g., 128K tokens, single KV head)
        scale_128k = float(project_tokens) / float(max(N, 1))

        return {
            "num_tokens": float(N),
            "num_leaves": float(M),
            "granularity_per_channel": 1.0 if self.granularity == "per_channel" else 0.0,
            "fp32_kv_bytes": float(fp32_kv_bytes),
            "fp16_kv_bytes": float(fp16_kv_bytes),
            "summary_bytes": float(summary_bytes),
            "quant_kv_bytes": float(quant_kv_bytes),
            "vanilla_birch_fp32_bytes": float(vanilla_birch_fp32_bytes),
            "vanilla_birch_fp16_bytes": float(vanilla_birch_fp16_bytes),
            "quant_p2p_all_resident_bytes": float(quant_all_resident_bytes),
            "quant_p2p_offload_vram_bytes": float(quant_offload_vram_bytes),
            "offloaded_host_ram_bytes": float(offloaded_bytes),
            "hot_leaf_fraction": float(k_hot) / float(M),
            # Compression ratios (>1.0 means smaller than baseline)
            "vanilla_overhead_vs_fp32": float(vanilla_birch_fp32_bytes) / float(fp32_kv_bytes),
            "vanilla_overhead_vs_fp16": float(vanilla_birch_fp16_bytes) / float(fp16_kv_bytes),
            "quant_kv_compression_vs_fp32": float(fp32_kv_bytes) / float(quant_kv_bytes),
            "quant_kv_compression_vs_fp16": float(fp16_kv_bytes) / float(quant_kv_bytes),
            "total_compression_vs_fp32": float(fp32_kv_bytes) / float(quant_all_resident_bytes),
            "total_compression_vs_fp16": float(fp16_kv_bytes) / float(quant_all_resident_bytes),
            "offload_compression_vs_fp32": float(fp32_kv_bytes) / float(quant_offload_vram_bytes),
            "offload_compression_vs_fp16": float(fp16_kv_bytes) / float(quant_offload_vram_bytes),
            "cold_leaf_pcie_fetch_us": float(cold_leaf_fetch_us),
            # Projected 128K-token single-KV-head VRAM (MB)
            "proj_128k_fp16_mb": (fp16_kv_bytes * scale_128k) / (1024.0 * 1024.0),
            "proj_128k_vanilla_birch_fp16_mb": (vanilla_birch_fp16_bytes * scale_128k) / (1024.0 * 1024.0),
            "proj_128k_quant_all_resident_mb": (quant_all_resident_bytes * scale_128k) / (1024.0 * 1024.0),
            "proj_128k_quant_offload_mb": (quant_offload_vram_bytes * scale_128k) / (1024.0 * 1024.0),
        }
