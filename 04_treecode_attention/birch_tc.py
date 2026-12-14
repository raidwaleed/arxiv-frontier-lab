from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp


@dataclass
class BirchTCConfig:
    """Configuration for BIRCH-TC Treecode Attention (arXiv:2612.18616)."""

    max_leaf_size: int = 64
    branching_factor: int = 16
    threshold: Optional[float] = None
    rank: int = 4
    beta: float = 2.2
    ucb_cap: float = 9.0
    quad_cap: float = 1.5
    tau_0: float = 0.05
    m_ref: int = 64
    tau_p2_ratio: float = 0.25
    use_outlier_guard: bool = False
    outlier_kappa_threshold: float = 2.45
    alpha_out: float = 1.0
    outlier_ucb_cap: float = 80.0

    def __post_init__(self) -> None:
        if self.max_leaf_size < 1 or self.max_leaf_size > 64:
            raise ValueError(f"max_leaf_size must be in [1, 64], got {self.max_leaf_size}")
        if self.branching_factor < 2:
            raise ValueError(f"branching_factor must be >= 2, got {self.branching_factor}")
        if self.rank < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")
        if self.tau_0 <= 0.0:
            raise ValueError(f"tau_0 must be > 0, got {self.tau_0}")


@dataclass
class LeafSummary:
    """P2M spectral summary for a single BIRCH leaf (Eq. 5-10)."""

    leaf_id: int
    n: int
    mu: np.ndarray          # (d,)
    v_bar: np.ndarray       # (d_v,)
    U: np.ndarray           # (d, r) orthonormal eigenvectors
    lam: np.ndarray         # (r,) top-r eigenvalues of centered key covariance
    W_p2: np.ndarray        # (d_v, r) projected cross-covariance (Eq. 9)
    radius: float
    indices: np.ndarray     # (n,) int64 token indices into K, V
    r_max: float = 0.0      # max_j ||k_j - mu||_2 (1 float per leaf)
    r_max_eff: float = 0.0  # clip((crest - kappa_0) / 0.5, 0, 1) * r_max
    crest_factor: float = 0.0  # r_max / radius (radial outlier ratio)


@dataclass
class RoutingDecision:
    """EVT-MAC zero-sort tier routing result with GQA-group union (Eq. 13-17)."""

    p2p_mask: np.ndarray        # (M,) bool - GQA union near-field
    p2_mask: np.ndarray         # (M,) bool - GQA union mid-field (p=2)
    p0_mask: np.ndarray         # (M,) bool - GQA union far-field (p=0)
    per_head_p2p: np.ndarray    # (G, M) bool
    per_head_p2: np.ndarray     # (G, M) bool
    p_ucb: np.ndarray           # (G, M) float64
    s_ucb: np.ndarray           # (G, M) float64
    log_z_tree: np.ndarray      # (G,) float64
    tau_p2p: float
    tau_p2: float


@dataclass
class AttentionResult:
    """Output and telemetry from a BIRCH-TC / baseline attention evaluation."""

    output: np.ndarray                  # (d_v,) or (G, d_v)
    log_z: np.ndarray                   # () or (G,)
    leaf_weights: np.ndarray            # (G, M)
    routing: Optional[RoutingDecision]
    p2p_leaf_fraction: float
    p2p_token_fraction: float
    p2_leaf_fraction: float
    p0_leaf_fraction: float
    mode: str


def exact_sdpa(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    scale: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Scaled Dot-Product Attention reference.

    Args:
        Q: Query vector of shape (d,) or GQA query group of shape (G, d).
        K: Keys of shape (N, d).
        V: Values of shape (N, d_v).
        scale: Dot-product scale factor. Defaults to 1 / sqrt(d).

    Returns:
        (output, log_z, weights) where:
            output has shape (d_v,) if Q is 1D else (G, d_v),
            log_z has shape () if Q is 1D else (G,),
            weights has shape (N,) if Q is 1D else (G, N).
    """
    K = np.asarray(K, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    Q_arr = np.asarray(Q, dtype=np.float64)
    squeeze = Q_arr.ndim == 1
    Q_2d = Q_arr[None, :] if squeeze else Q_arr
    d = K.shape[1]
    inv_sqrt_d = (1.0 / math.sqrt(d)) if scale is None else float(scale)

    logits = np.dot(Q_2d * inv_sqrt_d, K.T)  # (G, N)
    log_z = logsumexp(logits, axis=1)   # (G,)
    weights = np.exp(logits - log_z[:, None])  # (G, N)
    output = np.dot(weights, V)         # (G, d_v)

    if squeeze:
        return output[0], np.asarray(log_z[0], dtype=np.float64), weights[0]
    return output, log_z, weights


def _pad_orthonormal_columns(U_partial: np.ndarray, target_rank: int) -> np.ndarray:
    """Extend an orthonormal (d, k) matrix to (d, target_rank) with orthonormal columns."""
    d, k = U_partial.shape
    if k >= target_rank:
        return U_partial[:, :target_rank].copy()

    U = np.zeros((d, target_rank), dtype=np.float64)
    if k > 0:
        U[:, :k] = U_partial
    col = k
    # Complete orthonormal basis via modified Gram-Schmidt against canonical basis vectors.
    for e_idx in range(d):
        if col >= target_rank:
            break
        v = np.zeros(d, dtype=np.float64)
        v[e_idx] = 1.0
        for j in range(col):
            v -= np.dot(U[:, j], v) * U[:, j]
        norm = float(np.linalg.norm(v))
        if norm > 1e-10:
            U[:, col] = v / norm
            col += 1
    return U


def compute_leaf_summary(
    leaf_id: int,
    K_leaf: np.ndarray,
    V_leaf: np.ndarray,
    indices: np.ndarray,
    rank: int = 4,
    outlier_kappa_threshold: float = 2.45,
) -> LeafSummary:
    """Compute P2M spectral summary for a single leaf (Eq. 5-10).

    Computes count n, key centroid mu, mean value v_bar, top-r orthonormal
    eigenvectors U (d x r) and eigenvalues lam (r,) of centered key covariance
    Sigma = (1/n) * dK^T @ dK, projected cross-covariance:
        W_p2 = (1/n) * dV^T @ (dK @ U)  (Eq. 9),
    and the O(1) max key residual norm r_max = max_j ||k_j - mu||_2 for the
    Adaptive Outlier-Aware EVT-MAC Guard.
    """
    K_leaf = np.asarray(K_leaf, dtype=np.float64)
    V_leaf = np.asarray(V_leaf, dtype=np.float64)
    idx_arr = np.asarray(indices, dtype=np.int64)
    n, d = K_leaf.shape
    d_v = V_leaf.shape[1]
    r = min(rank, d)

    mu = K_leaf.mean(axis=0)
    v_bar = V_leaf.mean(axis=0)
    dK = K_leaf - mu[None, :]
    dV = V_leaf - v_bar[None, :]

    sq_dists = np.sum(dK * dK, axis=1)
    radius = float(math.sqrt(max(0.0, float(sq_dists.mean()))))
    r_max = float(math.sqrt(max(0.0, float(sq_dists.max())))) if n > 1 else 0.0
    crest_factor = (r_max / radius) if radius > 1e-12 else 0.0
    # Continuous gate: 0 for normal leaves (crest <= kappa_0), ramping to exact
    # Cauchy-Schwarz residual r_max once crest >= kappa_0 + 0.5.
    gate = min(1.0, max(0.0, (crest_factor - float(outlier_kappa_threshold)) / 0.5))
    r_max_eff = gate * r_max

    lam = np.zeros(rank, dtype=np.float64)
    if n <= 1:
        U_partial = np.zeros((d, 0), dtype=np.float64)
        U = _pad_orthonormal_columns(U_partial, r)
    else:
        # Thin SVD of dK / sqrt(n) gives exact eigendecomposition of (1/n) dK^T dK.
        scaled_dK = dK / math.sqrt(float(n))
        _, svals, Vt = np.linalg.svd(scaled_dK, full_matrices=False)
        k_avail = min(r, Vt.shape[0])
        U_partial = Vt[:k_avail].T  # (d, k_avail)
        lam[:k_avail] = svals[:k_avail] ** 2
        U = _pad_orthonormal_columns(U_partial, r)

    # If rank > d (rare edge case), zero-pad remaining columns.
    if r < rank:
        U_full = np.zeros((d, rank), dtype=np.float64)
        U_full[:, :r] = U
        U = U_full

    # Eq. 9: W_p2 = (1/n) * dV^T @ (dK @ U), shape (d_v, rank)
    W_p2 = np.dot(dV.T, np.dot(dK, U)) / float(n)

    return LeafSummary(
        leaf_id=leaf_id,
        n=n,
        mu=mu,
        v_bar=v_bar,
        U=U,
        lam=lam,
        W_p2=W_p2,
        radius=radius,
        indices=idx_arr,
        r_max=r_max,
        r_max_eff=r_max_eff,
        crest_factor=crest_factor,
    )


class _CFLeaf:
    """Mutable BIRCH leaf entry holding Clustering Feature (n, LS, SS) and token indices."""

    __slots__ = ("n", "ls", "ss", "indices", "centroid")

    def __init__(self, d: int) -> None:
        self.n: int = 0
        self.ls: np.ndarray = np.zeros(d, dtype=np.float64)
        self.ss: float = 0.0
        self.indices: List[int] = []
        self.centroid: np.ndarray = np.zeros(d, dtype=np.float64)

    def add_point(self, k: np.ndarray, idx: int) -> None:
        self.n += 1
        self.ls += k
        self.ss += float(np.dot(k, k))
        self.indices.append(idx)
        self.centroid = self.ls / float(self.n)

    def candidate_radius(self, k: np.ndarray) -> float:
        n_new = self.n + 1
        ls_new = self.ls + k
        ss_new = self.ss + float(np.dot(k, k))
        mu_sq = float(np.dot(ls_new, ls_new)) / (float(n_new) ** 2)
        var = max(0.0, ss_new / float(n_new) - mu_sq)
        return math.sqrt(var)

    @property
    def radius(self) -> float:
        if self.n <= 1:
            return 0.0
        mu_sq = float(np.dot(self.centroid, self.centroid))
        return math.sqrt(max(0.0, self.ss / float(self.n) - mu_sq))


class _CFInternalNode:
    """Internal CF-tree node storing child nodes (leaves or internal nodes) and their centroids."""

    __slots__ = ("children", "centroids", "is_leaf_parent")

    def __init__(self, is_leaf_parent: bool = True) -> None:
        self.children: List[object] = []
        self.centroids: List[np.ndarray] = []
        self.is_leaf_parent: bool = is_leaf_parent

    def summary_centroid(self) -> np.ndarray:
        if self.is_leaf_parent:
            total_n = sum(c.n for c in self.children)  # type: ignore[attr-defined]
            total_ls = sum(c.ls for c in self.children)  # type: ignore[attr-defined]
            return total_ls / float(max(total_n, 1))
        return np.mean(np.stack(self.centroids, axis=0), axis=0)


def _split_cf_leaf(leaf: _CFLeaf, K: np.ndarray) -> Tuple[_CFLeaf, _CFLeaf]:
    """Split an oversized BIRCH leaf into two leaves via farthest-pair seeding."""
    idx_arr = np.asarray(leaf.indices, dtype=np.int64)
    pts = K[idx_arr]  # (m, d)
    m, d = pts.shape

    # Find approximate farthest pair in O(m * d) via 2-sweep diameter heuristic
    # (exact for 1D and near-exact in high-D, avoids O(m^2) overhead when m<=65).
    # Since m <= 65, exact pairwise squared distance matrix is tiny (65x65) and fast!
    norms_sq = np.sum(pts * pts, axis=1)
    dist_sq = norms_sq[:, None] + norms_sq[None, :] - 2.0 * np.dot(pts, pts.T)
    flat_max = int(np.argmax(dist_sq))
    seed_a, seed_b = divmod(flat_max, m)
    if seed_a == seed_b:
        # Degenerate duplicate points: split evenly by index.
        mid = m // 2
        left_idx = idx_arr[:mid]
        right_idx = idx_arr[mid:]
    else:
        d_a = dist_sq[:, seed_a]
        d_b = dist_sq[:, seed_b]
        go_left = d_a <= d_b
        # Ensure neither side is empty even on ties.
        if np.all(go_left):
            go_left[seed_b] = False
        elif not np.any(go_left):
            go_left[seed_a] = True
        left_idx = idx_arr[go_left]
        right_idx = idx_arr[~go_left]

    leaf_a = _CFLeaf(d)
    leaf_b = _CFLeaf(d)

    pts_a = K[left_idx]
    leaf_a.n = int(left_idx.shape[0])
    leaf_a.ls = pts_a.sum(axis=0)
    leaf_a.ss = float(np.sum(pts_a * pts_a))
    leaf_a.indices = left_idx.tolist()
    leaf_a.centroid = leaf_a.ls / float(leaf_a.n)

    pts_b = K[right_idx]
    leaf_b.n = int(right_idx.shape[0])
    leaf_b.ls = pts_b.sum(axis=0)
    leaf_b.ss = float(np.sum(pts_b * pts_b))
    leaf_b.indices = right_idx.tolist()
    leaf_b.centroid = leaf_b.ls / float(leaf_b.n)

    return leaf_a, leaf_b


def _auto_birch_threshold(K: np.ndarray) -> float:
    """Estimate a sensible BIRCH leaf radius threshold from global key spread."""
    n = K.shape[0]
    if n <= 2:
        return 1.0
    sample = K[: min(n, 256)]
    global_mu = sample.mean(axis=0)
    rms_radius = float(math.sqrt(max(1e-8, float(np.mean(np.sum((sample - global_mu) ** 2, axis=1))))))
    # Target leaves with radius around 40% of global RMS spread.
    return max(1e-4, 0.40 * rms_radius)


class BirchTCIndex:
    """BIRCH-TC hierarchical metric leaf index and multipole attention engine."""

    def __init__(self, config: Optional[BirchTCConfig] = None) -> None:
        self.config: BirchTCConfig = config if config is not None else BirchTCConfig()
        self.K: Optional[np.ndarray] = None
        self.V: Optional[np.ndarray] = None
        self.leaves: List[LeafSummary] = []
        self._leaf_K: List[np.ndarray] = []
        self._leaf_V: List[np.ndarray] = []
        self._root: Optional[_CFInternalNode] = None
        self._cf_leaves: List[_CFLeaf] = []
        self._active_threshold: float = 0.0

        # Stacked vectorized summary tensors (populated by _finalize_summaries)
        self.mu_all: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.v_bar_all: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.U_all: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)
        self.lam_all: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.W_p2_all: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)
        self.n_all: np.ndarray = np.empty((0,), dtype=np.float64)
        self.log_n_all: np.ndarray = np.empty((0,), dtype=np.float64)
        self.r_max_all: np.ndarray = np.empty((0,), dtype=np.float64)
        self.r_max_eff_all: np.ndarray = np.empty((0,), dtype=np.float64)

    @property
    def num_leaves(self) -> int:
        return len(self.leaves)

    @property
    def num_tokens(self) -> int:
        return 0 if self.K is None else int(self.K.shape[0])

    @property
    def dim(self) -> int:
        return 0 if self.K is None else int(self.K.shape[1])

    @property
    def value_dim(self) -> int:
        return 0 if self.V is None else int(self.V.shape[1])

    def build(self, K: np.ndarray, V: np.ndarray) -> "BirchTCIndex":
        """Build BIRCH CF-tree leaves and P2M spectral summaries from (K, V)."""
        K_arr = np.asarray(K, dtype=np.float64)
        V_arr = np.asarray(V, dtype=np.float64)
        if K_arr.ndim != 2 or V_arr.ndim != 2:
            raise ValueError("K and V must be 2D arrays of shape (N, d) and (N, d_v)")
        if K_arr.shape[0] != V_arr.shape[0]:
            raise ValueError(f"Mismatched lengths: K={K_arr.shape[0]}, V={V_arr.shape[0]}")
        if K_arr.shape[0] == 0:
            raise ValueError("Cannot build BirchTCIndex on empty K, V")

        self.K = K_arr
        self.V = V_arr
        n_tokens, d = K_arr.shape
        threshold = (
            float(self.config.threshold)
            if self.config.threshold is not None
            else _auto_birch_threshold(K_arr)
        )
        self._active_threshold = threshold
        max_leaf = self.config.max_leaf_size
        B = self.config.branching_factor

        # Build two-level CF-tree (internal routing nodes -> leaf CF entries).
        # Using contiguous centroid caches per internal node keeps O(N * sqrt(M) * d) very fast.
        root = _CFInternalNode(is_leaf_parent=True)
        first_leaf = _CFLeaf(d)
        first_leaf.add_point(K_arr[0], 0)
        root.children.append(first_leaf)
        root.centroids.append(first_leaf.centroid)

        for idx in range(1, n_tokens):
            k = K_arr[idx]
            path: List[Tuple[_CFInternalNode, int]] = []
            node = root
            while not node.is_leaf_parent:
                c_mat = np.asarray(node.centroids, dtype=np.float64)
                dists = np.sum((c_mat - k[None, :]) ** 2, axis=1)
                best_i = int(np.argmin(dists))
                path.append((node, best_i))
                node = node.children[best_i]  # type: ignore[assignment]

            # Find closest leaf under `node`
            c_mat = np.asarray(node.centroids, dtype=np.float64)
            dists = np.sum((c_mat - k[None, :]) ** 2, axis=1)
            best_j = int(np.argmin(dists))
            target_leaf: _CFLeaf = node.children[best_j]  # type: ignore[assignment]

            # Absorb if within radius threshold (and strictly respecting max_leaf_size after split)
            if target_leaf.candidate_radius(k) <= threshold:
                target_leaf.add_point(k, idx)
                node.centroids[best_j] = target_leaf.centroid
                if target_leaf.n > max_leaf:
                    leaf_a, leaf_b = _split_cf_leaf(target_leaf, K_arr)
                    node.children[best_j] = leaf_a
                    node.centroids[best_j] = leaf_a.centroid
                    node.children.append(leaf_b)
                    node.centroids.append(leaf_b.centroid)
            else:
                new_leaf = _CFLeaf(d)
                new_leaf.add_point(k, idx)
                node.children.append(new_leaf)
                node.centroids.append(new_leaf.centroid)

            # Split internal node if branching factor exceeded
            curr_node = node
            while len(curr_node.children) > B:
                left_node, right_node = self._split_internal(curr_node)
                if not path:
                    new_root = _CFInternalNode(is_leaf_parent=False)
                    new_root.children = [left_node, right_node]
                    new_root.centroids = [
                        left_node.summary_centroid(),
                        right_node.summary_centroid(),
                    ]
                    root = new_root
                    break
                parent, parent_idx = path.pop()
                parent.children[parent_idx] = left_node
                parent.centroids[parent_idx] = left_node.summary_centroid()
                parent.children.append(right_node)
                parent.centroids.append(right_node.summary_centroid())
                curr_node = parent

            # Refresh ancestor centroids along path
            for anc, anc_idx in reversed(path):
                anc.centroids[anc_idx] = anc.children[anc_idx].summary_centroid()  # type: ignore[attr-defined]

        self._root = root
        self._cf_leaves = self._collect_leaves(root)
        self._finalize_summaries()
        return self

    def append(self, k: np.ndarray, v: np.ndarray) -> int:
        """Incrementally append one (key, value) token (autoregressive decoding)."""
        if self.K is None or self.V is None or self._root is None:
            self.build(np.asarray(k, dtype=np.float64)[None, :], np.asarray(v, dtype=np.float64)[None, :])
            return 0

        k_vec = np.asarray(k, dtype=np.float64).reshape(1, -1)
        v_vec = np.asarray(v, dtype=np.float64).reshape(1, -1)
        new_idx = self.K.shape[0]
        self.K = np.vstack([self.K, k_vec])
        self.V = np.vstack([self.V, v_vec])
        k_1d = self.K[new_idx]

        # Traverse to closest leaf
        node = self._root
        path: List[Tuple[_CFInternalNode, int]] = []
        while not node.is_leaf_parent:
            c_mat = np.asarray(node.centroids, dtype=np.float64)
            best_i = int(np.argmin(np.sum((c_mat - k_1d[None, :]) ** 2, axis=1)))
            path.append((node, best_i))
            node = node.children[best_i]  # type: ignore[assignment]

        c_mat = np.asarray(node.centroids, dtype=np.float64)
        best_j = int(np.argmin(np.sum((c_mat - k_1d[None, :]) ** 2, axis=1)))
        target_leaf: _CFLeaf = node.children[best_j]  # type: ignore[assignment]

        if target_leaf.candidate_radius(k_1d) <= self._active_threshold:
            target_leaf.add_point(k_1d, new_idx)
            node.centroids[best_j] = target_leaf.centroid
            if target_leaf.n > self.config.max_leaf_size:
                leaf_a, leaf_b = _split_cf_leaf(target_leaf, self.K)
                node.children[best_j] = leaf_a
                node.centroids[best_j] = leaf_a.centroid
                node.children.append(leaf_b)
                node.centroids.append(leaf_b.centroid)
        else:
            new_leaf = _CFLeaf(self.K.shape[1])
            new_leaf.add_point(k_1d, new_idx)
            node.children.append(new_leaf)
            node.centroids.append(new_leaf.centroid)

        for anc, anc_idx in reversed(path):
            anc.centroids[anc_idx] = anc.children[anc_idx].summary_centroid()  # type: ignore[attr-defined]

        self._cf_leaves = self._collect_leaves(self._root)
        self._finalize_summaries()
        return new_idx

    def _split_internal(self, node: _CFInternalNode) -> Tuple[_CFInternalNode, _CFInternalNode]:
        c_mat = np.asarray(node.centroids, dtype=np.float64)
        m = c_mat.shape[0]
        norms_sq = np.sum(c_mat * c_mat, axis=1)
        dist_sq = norms_sq[:, None] + norms_sq[None, :] - 2.0 * np.dot(c_mat, c_mat.T)
        seed_a, seed_b = divmod(int(np.argmax(dist_sq)), m)
        if seed_a == seed_b:
            go_left = np.arange(m) < (m // 2)
        else:
            go_left = dist_sq[:, seed_a] <= dist_sq[:, seed_b]
            if np.all(go_left):
                go_left[seed_b] = False
            elif not np.any(go_left):
                go_left[seed_a] = True

        left = _CFInternalNode(is_leaf_parent=node.is_leaf_parent)
        right = _CFInternalNode(is_leaf_parent=node.is_leaf_parent)
        for i in range(m):
            target = left if go_left[i] else right
            target.children.append(node.children[i])
            target.centroids.append(node.centroids[i])
        return left, right

    def _collect_leaves(self, node: _CFInternalNode) -> List[_CFLeaf]:
        if node.is_leaf_parent:
            return list(node.children)  # type: ignore[arg-type]
        out: List[_CFLeaf] = []
        for child in node.children:
            out.extend(self._collect_leaves(child))  # type: ignore[arg-type]
        return out

    def _finalize_summaries(self) -> None:
        assert self.K is not None and self.V is not None
        self.leaves = []
        self._leaf_K = []
        self._leaf_V = []
        rank = self.config.rank

        for leaf_id, cf_leaf in enumerate(self._cf_leaves):
            idx_arr = np.asarray(cf_leaf.indices, dtype=np.int64)
            K_leaf = self.K[idx_arr]
            V_leaf = self.V[idx_arr]
            summary = compute_leaf_summary(
                leaf_id=leaf_id,
                K_leaf=K_leaf,
                V_leaf=V_leaf,
                indices=idx_arr,
                rank=rank,
                outlier_kappa_threshold=self.config.outlier_kappa_threshold,
            )
            self.leaves.append(summary)
            self._leaf_K.append(K_leaf)
            self._leaf_V.append(V_leaf)

        self.mu_all = np.stack([lf.mu for lf in self.leaves], axis=0)          # (M, d)
        self.v_bar_all = np.stack([lf.v_bar for lf in self.leaves], axis=0)    # (M, d_v)
        self.U_all = np.stack([lf.U for lf in self.leaves], axis=0)            # (M, d, r)
        self.lam_all = np.stack([lf.lam for lf in self.leaves], axis=0)        # (M, r)
        self.W_p2_all = np.stack([lf.W_p2 for lf in self.leaves], axis=0)      # (M, d_v, r)
        self.n_all = np.asarray([lf.n for lf in self.leaves], dtype=np.float64)
        self.log_n_all = np.log(self.n_all)
        self.r_max_all = np.asarray([lf.r_max for lf in self.leaves], dtype=np.float64)
        self.r_max_eff_all = np.asarray([lf.r_max_eff for lf in self.leaves], dtype=np.float64)

    def _prepare_query(self, Q: np.ndarray, scale: Optional[float] = None) -> Tuple[np.ndarray, bool]:
        Q_arr = np.asarray(Q, dtype=np.float64)
        squeeze = Q_arr.ndim == 1
        Q_2d = Q_arr[None, :] if squeeze else Q_arr
        inv_sqrt_d = (1.0 / math.sqrt(self.dim)) if scale is None else float(scale)
        return Q_2d * inv_sqrt_d, squeeze

    def monopole_m2p(self, Q_tilde: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized M2P Monopole (p=0, Eq. 5) for all query heads and leaves.

        Returns:
            log_z_0: (G, M) where log_z_0[g, C] = log(n_C) + q_tilde_g^T mu_C
            v_0:     (G, M, d_v) broadcast leaf mean values v_bar_C
        """
        s_mu = np.dot(Q_tilde, self.mu_all.T)  # (G, M)
        log_z_0 = self.log_n_all[None, :] + s_mu
        v_0 = np.broadcast_to(
            self.v_bar_all[None, :, :],
            (Q_tilde.shape[0], self.num_leaves, self.value_dim),
        )
        return log_z_0, v_0

    def quadrupole_m2p(
        self, Q_tilde: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized M2P Stein-Tilted Rank-r Quadrupole (p=2, Eq. 6-10).

        Computes:
            c = U^T @ q_tilde                          -> (G, M, r)
            sigma_hat^2 = sum(lam * c^2)               -> (G, M)
            log Z^(2) = log(n) + s_mu + min(0.5*sigma_hat^2, quad_cap)
            v_tilted = v_bar + W_p2 @ c                -> (G, M, d_v)

        Returns:
            (log_z_2, v_2, sigma_hat_sq, c)
        """
        s_mu = np.dot(Q_tilde, self.mu_all.T)  # (G, M)
        # c[g, m, r] = sum_d Q_tilde[g, d] * U_all[m, d, r]
        c = np.einsum("gd,mdr->gmr", Q_tilde, self.U_all)  # (G, M, r)
        sigma_hat_sq = np.sum(self.lam_all[None, :, :] * (c * c), axis=2)  # (G, M)
        sigma_hat_sq = np.maximum(0.0, sigma_hat_sq)

        quad_boost = np.minimum(0.5 * sigma_hat_sq, self.config.quad_cap)
        log_z_2 = self.log_n_all[None, :] + s_mu + quad_boost

        # v_tilt[g, m, d_v] = v_bar[m, d_v] + sum_r W_p2[m, d_v, r] * c[g, m, r]
        tilt = np.einsum("mvr,gmr->gmv", self.W_p2_all, c)
        v_2 = self.v_bar_all[None, :, :] + tilt
        return log_z_2, v_2, sigma_hat_sq, c

    def compute_thresholds(self, num_leaves: Optional[int] = None) -> Tuple[float, float]:
        """Compute adaptive EVT-MAC thresholds tau_p2p(M) and tau_p2(M) (Eq. 16-17).

        tau_p2p(M) = tau_0 * min(1, (M_ref / M)^0.75)
        tau_p2(M)  = 0.25 * tau_p2p(M)
        """
        M = self.num_leaves if num_leaves is None else int(num_leaves)
        M = max(1, M)
        scale_factor = min(1.0, (float(self.config.m_ref) / float(M)) ** 0.75)
        tau_p2p = float(self.config.tau_0) * scale_factor
        tau_p2 = float(self.config.tau_p2_ratio) * tau_p2p
        return tau_p2p, tau_p2

    def route_evt_mac(
        self,
        Q_tilde: np.ndarray,
        use_outlier_guard: Optional[bool] = None,
    ) -> RoutingDecision:
        """EVT-MAC Zero-Sort Routing with GQA-Group Union (Eq. 13-17).

        When use_outlier_guard is enabled (via config or argument), applies the
        1-float-per-leaf Adaptive Outlier-Aware EVT-MAC Guard:
            s_ucb = q_tilde^T mu + min(max(beta * sigma_hat, alpha_out * ||q_tilde|| * r_max_eff), ucb_cap)
        where r_max_eff = clip((r_max / radius - kappa_0) / 0.5, 0, 1) * r_max.
        """
        s_mu = np.dot(Q_tilde, self.mu_all.T)  # (G, M)
        c = np.einsum("gd,mdr->gmr", Q_tilde, self.U_all)  # (G, M, r)
        sigma_hat_sq = np.maximum(0.0, np.sum(self.lam_all[None, :, :] * (c * c), axis=2))
        sigma_hat = np.sqrt(sigma_hat_sq)

        # Eq. 13-14: Gaussian EVT-MAC UCB and uncorrupted denominator Z_tree_gauss
        # Keeping Z_tree purely Gaussian prevents Cauchy-Schwarz outlier bounds on
        # crest-flagged leaves from inflating Z_tree and starving other hot leaves.
        boost_gauss = np.minimum(self.config.beta * sigma_hat, self.config.ucb_cap)
        s_ucb_gauss = s_mu + boost_gauss
        log_weighted_gauss = self.log_n_all[None, :] + s_ucb_gauss  # (G, M)
        log_z_tree = logsumexp(log_weighted_gauss, axis=1)          # (G,)
        p_ucb = np.exp(log_weighted_gauss - log_z_tree[:, None])    # (G, M)

        tau_p2p, tau_p2 = self.compute_thresholds(self.num_leaves)

        # Zero-sort direct threshold comparison per head (Gaussian EVT-MAC)
        per_head_p2p = p_ucb >= tau_p2p
        s_ucb = s_ucb_gauss

        guard_on = (
            self.config.use_outlier_guard
            if use_outlier_guard is None
            else bool(use_outlier_guard)
        )
        if guard_on:
            q_norm = np.linalg.norm(Q_tilde, axis=1, keepdims=True)  # (G, 1)
            outlier_boost = np.minimum(
                self.config.alpha_out * q_norm * self.r_max_eff_all[None, :],
                self.config.outlier_ucb_cap,
            )
            has_outlier = self.r_max_eff_all[None, :] > 0.0
            s_ucb_out = s_mu + outlier_boost
            # Compare crest-flagged leaves in overflow-free log space against Z_tree_gauss:
            # log(n_C) + s_ucb_out - log_z_tree >= log(tau_p2p)
            log_ratio_out = (self.log_n_all[None, :] + s_ucb_out) - log_z_tree[:, None]
            out_p2p = has_outlier & (log_ratio_out >= math.log(max(tau_p2p, 1e-30)))
            per_head_p2p = per_head_p2p | out_p2p
            s_ucb = np.where(has_outlier, np.maximum(s_ucb_gauss, s_ucb_out), s_ucb_gauss)

        per_head_p2 = (p_ucb >= tau_p2) & (~per_head_p2p)

        # GQA-group union across G query heads
        p2p_mask = np.any(per_head_p2p, axis=0)
        p2_mask = np.any(per_head_p2, axis=0) & (~p2p_mask)
        p0_mask = ~(p2p_mask | p2_mask)

        return RoutingDecision(
            p2p_mask=p2p_mask,
            p2_mask=p2_mask,
            p0_mask=p0_mask,
            per_head_p2p=per_head_p2p,
            per_head_p2=per_head_p2,
            p_ucb=p_ucb,
            s_ucb=s_ucb,
            log_z_tree=log_z_tree,
            tau_p2p=tau_p2p,
            tau_p2=tau_p2,
        )

    def _p2p_leaf_eval(
        self, Q_tilde: np.ndarray, leaf_id: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate exact Particle-to-Particle attention inside a single leaf."""
        K_leaf = self._leaf_K[leaf_id]  # (n_C, d)
        V_leaf = self._leaf_V[leaf_id]  # (n_C, d_v)
        logits = np.dot(Q_tilde, K_leaf.T)     # (G, n_C)
        log_z_c = logsumexp(logits, axis=1)  # (G,)
        w_c = np.exp(logits - log_z_c[:, None])  # (G, n_C)
        v_c = np.dot(w_c, V_leaf)              # (G, d_v)
        return log_z_c, v_c

    def attend(
        self,
        Q: np.ndarray,
        mode: str = "birch_tc",
        scale: Optional[float] = None,
    ) -> AttentionResult:
        """Evaluate attention using BIRCH-TC or an ablation/baseline mode.

        Modes:
            - "birch_tc": Full BIRCH-TC (EVT-MAC routing -> P2P / p=2 / p=0).
            - "birch_tc_outlier_guard": Full BIRCH-TC with Adaptive Outlier-Aware EVT-MAC Guard.
            - "birch_drop": Hard-Pruning baseline (keeps only EVT-MAC P2P leaves, drops far-field).
            - "monopole": EVT-MAC P2P leaves + p=0 monopole on all non-P2P leaves.
            - "pure_monopole": p=0 monopole on all leaves (zero P2P).
            - "pure_quadrupole": p=2 Stein quadrupole on all leaves (zero P2P).
        """
        if self.K is None or self.V is None:
            raise RuntimeError("Index is empty; call build(K, V) first.")

        valid_modes = {
            "birch_tc",
            "birch_tc_outlier_guard",
            "birch_drop",
            "monopole",
            "pure_monopole",
            "pure_quadrupole",
        }
        if mode not in valid_modes:
            raise ValueError(f"Unknown mode '{mode}'. Expected one of {sorted(valid_modes)}")

        Q_tilde, squeeze = self._prepare_query(Q, scale=scale)
        G = Q_tilde.shape[0]
        M = self.num_leaves
        d_v = self.value_dim

        guard_override = True if mode == "birch_tc_outlier_guard" else None
        routing = self.route_evt_mac(Q_tilde, use_outlier_guard=guard_override)

        if mode == "pure_monopole":
            log_z_leaves, v_leaves = self.monopole_m2p(Q_tilde)
            log_z_total = logsumexp(log_z_leaves, axis=1)
            leaf_weights = np.exp(log_z_leaves - log_z_total[:, None])
            output = np.einsum("gm,gmv->gv", leaf_weights, v_leaves)
            return AttentionResult(
                output=output[0] if squeeze else output,
                log_z=np.asarray(log_z_total[0]) if squeeze else log_z_total,
                leaf_weights=leaf_weights,
                routing=routing,
                p2p_leaf_fraction=0.0,
                p2p_token_fraction=0.0,
                p2_leaf_fraction=0.0,
                p0_leaf_fraction=1.0,
                mode=mode,
            )

        if mode == "pure_quadrupole":
            log_z_leaves, v_leaves, _, _ = self.quadrupole_m2p(Q_tilde)
            log_z_total = logsumexp(log_z_leaves, axis=1)
            leaf_weights = np.exp(log_z_leaves - log_z_total[:, None])
            output = np.einsum("gm,gmv->gv", leaf_weights, v_leaves)
            return AttentionResult(
                output=output[0] if squeeze else output,
                log_z=np.asarray(log_z_total[0]) if squeeze else log_z_total,
                leaf_weights=leaf_weights,
                routing=routing,
                p2p_leaf_fraction=0.0,
                p2p_token_fraction=0.0,
                p2_leaf_fraction=1.0,
                p0_leaf_fraction=0.0,
                mode=mode,
            )

        p2p_mask = routing.p2p_mask.copy()
        p2_mask = routing.p2_mask.copy()
        p0_mask = routing.p0_mask.copy()

        if mode == "birch_drop":
            # Hard-Pruning: keep only P2P leaves (fallback to top-1 UCB leaf if empty).
            if not np.any(p2p_mask):
                top_leaf = int(np.argmax(np.max(routing.p_ucb, axis=0)))
                p2p_mask[top_leaf] = True
            p2p_ids = np.flatnonzero(p2p_mask)
            log_z_leaves = np.full((G, M), -np.inf, dtype=np.float64)
            v_leaves = np.zeros((G, M, d_v), dtype=np.float64)
            for lid in p2p_ids:
                lz_c, v_c = self._p2p_leaf_eval(Q_tilde, int(lid))
                log_z_leaves[:, lid] = lz_c
                v_leaves[:, lid, :] = v_c
            log_z_total = logsumexp(log_z_leaves, axis=1)
            leaf_weights = np.zeros((G, M), dtype=np.float64)
            leaf_weights[:, p2p_ids] = np.exp(
                log_z_leaves[:, p2p_ids] - log_z_total[:, None]
            )
            output = np.einsum("gm,gmv->gv", leaf_weights, v_leaves)
            p2p_tokens = float(self.n_all[p2p_mask].sum())
            return AttentionResult(
                output=output[0] if squeeze else output,
                log_z=np.asarray(log_z_total[0]) if squeeze else log_z_total,
                leaf_weights=leaf_weights,
                routing=routing,
                p2p_leaf_fraction=float(p2p_ids.shape[0]) / float(M),
                p2p_token_fraction=p2p_tokens / float(self.num_tokens),
                p2_leaf_fraction=0.0,
                p0_leaf_fraction=0.0,
                mode=mode,
            )

        # Initialize all leaves with monopole p=0
        log_z_0, v_0 = self.monopole_m2p(Q_tilde)
        log_z_leaves = log_z_0.copy()
        v_leaves = v_0.copy()

        # Upgrade p=2 leaves for full BIRCH-TC (with or without outlier guard)
        if mode in ("birch_tc", "birch_tc_outlier_guard") and np.any(p2_mask):
            log_z_2, v_2, _, _ = self.quadrupole_m2p(Q_tilde)
            p2_ids = np.flatnonzero(p2_mask)
            log_z_leaves[:, p2_ids] = log_z_2[:, p2_ids]
            v_leaves[:, p2_ids, :] = v_2[:, p2_ids, :]
            effective_p2_frac = float(p2_ids.shape[0]) / float(M)
            effective_p0_frac = float(np.sum(p0_mask)) / float(M)
        else:
            # Monopole-only: all non-P2P leaves stay at p=0
            effective_p2_frac = 0.0
            effective_p0_frac = float(np.sum(~p2p_mask)) / float(M)

        # Evaluate P2P leaves exactly
        p2p_ids = np.flatnonzero(p2p_mask)
        for lid in p2p_ids:
            lz_c, v_c = self._p2p_leaf_eval(Q_tilde, int(lid))
            log_z_leaves[:, lid] = lz_c
            v_leaves[:, lid, :] = v_c

        log_z_total = logsumexp(log_z_leaves, axis=1)
        leaf_weights = np.exp(log_z_leaves - log_z_total[:, None])
        output = np.einsum("gm,gmv->gv", leaf_weights, v_leaves)

        p2p_tokens = float(self.n_all[p2p_mask].sum()) if p2p_ids.size > 0 else 0.0
        return AttentionResult(
            output=output[0] if squeeze else output,
            log_z=np.asarray(log_z_total[0]) if squeeze else log_z_total,
            leaf_weights=leaf_weights,
            routing=routing,
            p2p_leaf_fraction=float(p2p_ids.shape[0]) / float(M),
            p2p_token_fraction=p2p_tokens / float(self.num_tokens),
            p2_leaf_fraction=effective_p2_frac,
            p0_leaf_fraction=effective_p0_frac,
            mode=mode,
        )


def exact_leaf_weights(
    exact_token_weights: np.ndarray,
    leaves: Sequence[LeafSummary],
) -> np.ndarray:
    """Aggregate exact token-level softmax weights into per-leaf probability mass (G, M)."""
    w = np.asarray(exact_token_weights, dtype=np.float64)
    if w.ndim == 1:
        w = w[None, :]
    G = w.shape[0]
    M = len(leaves)
    leaf_w = np.zeros((G, M), dtype=np.float64)
    for m, lf in enumerate(leaves):
        leaf_w[:, m] = w[:, lf.indices].sum(axis=1)
    return leaf_w


def leaf_kl_divergence(
    p_exact_leaf: np.ndarray,
    q_approx_leaf: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Mean KL(P_exact_leaf || Q_approx_leaf) across GQA heads (in nats)."""
    p = np.asarray(p_exact_leaf, dtype=np.float64)
    q = np.asarray(q_approx_leaf, dtype=np.float64)
    p_safe = np.clip(p, eps, 1.0)
    q_safe = np.clip(q, eps, 1.0)
    p_safe = p_safe / p_safe.sum(axis=-1, keepdims=True)
    q_safe = q_safe / q_safe.sum(axis=-1, keepdims=True)
    kl = np.sum(p_safe * (np.log(p_safe) - np.log(q_safe)), axis=-1)
    return float(max(0.0, float(np.mean(kl))))


def compute_attention_metrics(
    exact_output: np.ndarray,
    exact_token_weights: np.ndarray,
    approx_result: AttentionResult,
    leaves: Sequence[LeafSummary],
) -> Dict[str, float]:
    """Compute relative/absolute L2 error, cosine similarity, leaf KL, and P2P fraction."""
    ex_out = np.asarray(exact_output, dtype=np.float64)
    ap_out = np.asarray(approx_result.output, dtype=np.float64)
    if ex_out.ndim == 1:
        ex_out = ex_out[None, :]
        ap_out = ap_out[None, :]

    diff_norms = np.linalg.norm(ap_out - ex_out, axis=1)
    ex_norms = np.linalg.norm(ex_out, axis=1)
    ap_norms = np.linalg.norm(ap_out, axis=1)

    rel_l2 = float(np.mean(diff_norms / np.maximum(ex_norms, 1e-12)))
    abs_l2 = float(np.mean(diff_norms))
    cos_sim = float(
        np.mean(
            np.sum(ex_out * ap_out, axis=1) / np.maximum(ex_norms * ap_norms, 1e-12)
        )
    )

    ex_leaf_w = exact_leaf_weights(exact_token_weights, leaves)
    kl = leaf_kl_divergence(ex_leaf_w, approx_result.leaf_weights)

    return {
        "rel_l2_error": rel_l2,
        "abs_l2_error": abs_l2,
        "cosine_sim": cos_sim,
        "leaf_kl_div": kl,
        "p2p_leaf_fraction": approx_result.p2p_leaf_fraction,
        "p2p_token_fraction": approx_result.p2p_token_fraction,
        "p2_leaf_fraction": approx_result.p2_leaf_fraction,
        "p0_leaf_fraction": approx_result.p0_leaf_fraction,
    }
