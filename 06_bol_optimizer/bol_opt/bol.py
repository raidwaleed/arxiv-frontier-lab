from __future__ import annotations

import itertools
import math
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Suppress spurious Apple Silicon Accelerate FPU status warnings in NumPy 2.0.x matmul
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Weight-Space Feature Maps (arXiv:2612.18909, Eqs. 5-8)
# ---------------------------------------------------------------------------


def inverse_stereographic_projection(X: np.ndarray) -> np.ndarray:
    """Inverse stereographic projection P(x) onto the unit d-sphere S^d (Eq. 6).

    P(x) = (2x, ||x||^2 - 1) / (||x||^2 + 1) in R^{d+1}, with ||P(x)||_2 = 1.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    squeeze = X_arr.ndim == 1
    if squeeze:
        X_arr = X_arr[None, :]
    norm_sq = np.sum(X_arr * X_arr, axis=1, keepdims=True)
    denom = norm_sq + 1.0
    projected = np.concatenate([2.0 * X_arr / denom, (norm_sq - 1.0) / denom], axis=1)
    return projected[0] if squeeze else projected


class FeatureMap(ABC):
    """Base interface for weight-space feature maps phi: R^d -> R^p."""

    @property
    @abstractmethod
    def feature_dim(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def __call__(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def prior_variances(self, base_var: float = 1.0) -> np.ndarray:
        """Default diagonal prior variances for weights associated with this map."""
        return np.full(self.feature_dim, float(base_var), dtype=np.float64)


class StereographicPolyFeatureMap(FeatureMap):
    """Inverse stereographic projection (Eq. 6) + polynomial expansion Psi_m (Eq. 5).

    Maps x -> u = P(x) in S^d, then forms all monomials of total degree 0 <= k <= degree.
    When ``multinomial_scaling=True``, each monomial u^alpha of degree k is scaled by
    sqrt(k! / prod(alpha_j!)), so that
        <Psi_m(u), Psi_m(v)> = sum_{k=0}^m (u^T v)^k.
    """

    def __init__(
        self,
        input_dim: int,
        degree: int = 2,
        scale: float = 1.0,
        multinomial_scaling: bool = True,
        degree_decay: float = 1.0,
    ) -> None:
        if input_dim < 1:
            raise ValueError("input_dim must be >= 1")
        if degree < 0:
            raise ValueError("degree must be >= 0")
        if scale <= 0.0:
            raise ValueError("scale must be > 0")

        self.input_dim = int(input_dim)
        self.degree = int(degree)
        self.scale = float(scale)
        self.multinomial_scaling = bool(multinomial_scaling)
        self.degree_decay = float(degree_decay)

        sphere_dim = self.input_dim + 1
        self._sphere_dim = sphere_dim
        self._monomial_indices: List[Tuple[int, ...]] = []
        self._monomial_scales: List[float] = []
        self._monomial_degrees: List[int] = []

        for deg in range(self.degree + 1):
            deg_weight = self.degree_decay ** (0.5 * deg)
            if deg == 0:
                self._monomial_indices.append(())
                self._monomial_scales.append(1.0)
                self._monomial_degrees.append(0)
            else:
                fact_deg = math.factorial(deg)
                for comb in itertools.combinations_with_replacement(range(sphere_dim), deg):
                    if self.multinomial_scaling:
                        counts: Dict[int, int] = {}
                        for idx in comb:
                            counts[idx] = counts.get(idx, 0) + 1
                        denom = 1
                        for c in counts.values():
                            denom *= math.factorial(c)
                        coeff = math.sqrt(fact_deg / float(denom))
                    else:
                        coeff = 1.0
                    self._monomial_indices.append(comb)
                    self._monomial_scales.append(coeff * deg_weight)
                    self._monomial_degrees.append(deg)

        # Precompute vectorized index arrays for fast degree-2 evaluation.
        self._deg2_i: Optional[np.ndarray] = None
        self._deg2_j: Optional[np.ndarray] = None
        self._deg2_scales: Optional[np.ndarray] = None
        if self.degree == 2:
            tri_i, tri_j = np.triu_indices(sphere_dim)
            self._deg2_i = tri_i
            self._deg2_j = tri_j
            scales = np.where(tri_i == tri_j, 1.0, math.sqrt(2.0)) if self.multinomial_scaling else np.ones_like(tri_i, dtype=np.float64)
            self._deg2_scales = scales * (self.degree_decay ** 1.0)

    @property
    def feature_dim(self) -> int:
        return len(self._monomial_indices)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[None, :]
        if X_arr.shape[1] != self.input_dim:
            raise ValueError(f"Expected input dim {self.input_dim}, got {X_arr.shape[1]}")

        U = inverse_stereographic_projection(X_arr / self.scale)
        n = U.shape[0]

        if self.degree == 0:
            return np.ones((n, 1), dtype=np.float64)
        if self.degree == 1:
            deg1_scale = self.degree_decay ** 0.5
            return np.concatenate([np.ones((n, 1), dtype=np.float64), U * deg1_scale], axis=1)
        if self.degree == 2 and self._deg2_i is not None and self._deg2_j is not None and self._deg2_scales is not None:
            deg1_scale = self.degree_decay ** 0.5
            deg2 = (U[:, self._deg2_i] * U[:, self._deg2_j]) * self._deg2_scales[None, :]
            return np.concatenate(
                [np.ones((n, 1), dtype=np.float64), U * deg1_scale, deg2],
                axis=1,
            )

        # General degree m >= 3
        Phi = np.empty((n, self.feature_dim), dtype=np.float64)
        for col, (comb, coeff) in enumerate(zip(self._monomial_indices, self._monomial_scales)):
            if len(comb) == 0:
                Phi[:, col] = 1.0
            else:
                prod = np.ones(n, dtype=np.float64)
                for idx in comb:
                    prod *= U[:, idx]
                Phi[:, col] = coeff * prod
        return Phi


class RandomFourierFeatureMap(FeatureMap):
    """Random Fourier Features phi_RFF(x) = sqrt(2 / D) * cos(Omega x + b) (Eq. 7).

    Supports shift-invariant RBF (squared exponential) and Matern (nu=1.5, 2.5) spectral
    densities, with an optional constant bias feature.
    """

    def __init__(
        self,
        input_dim: int,
        num_features: int = 256,
        lengthscale: float = 1.0,
        kernel: str = "rbf",
        include_bias: bool = False,
        seed: int = 0,
    ) -> None:
        if input_dim < 1:
            raise ValueError("input_dim must be >= 1")
        if num_features < 1:
            raise ValueError("num_features must be >= 1")
        if lengthscale <= 0.0:
            raise ValueError("lengthscale must be > 0")

        self.input_dim = int(input_dim)
        self.num_features = int(num_features)
        self.lengthscale = float(lengthscale)
        self.kernel = kernel.lower()
        self.include_bias = bool(include_bias)

        rng = np.random.default_rng(seed)
        if self.kernel == "rbf":
            self.omega = rng.normal(0.0, 1.0 / self.lengthscale, size=(self.num_features, self.input_dim))
        elif self.kernel in ("matern32", "matern52"):
            nu = 1.5 if self.kernel == "matern32" else 2.5
            # Spectral density of Matern-nu in R^d is multivariate Student-t with 2*nu dof
            # and scale sqrt(2*nu)/ell * sqrt(1/(2*nu)) = 1/ell when using Gamma(nu, 1)/nu.
            z = rng.normal(0.0, 1.0, size=(self.num_features, self.input_dim))
            g = rng.gamma(shape=nu, scale=1.0, size=(self.num_features, 1)) / nu
            self.omega = (z / np.sqrt(g)) / self.lengthscale
        else:
            raise ValueError(f"Unsupported kernel '{kernel}'. Use 'rbf', 'matern32', or 'matern52'.")

        self.bias = rng.uniform(0.0, 2.0 * math.pi, size=(self.num_features,))
        self._scale = math.sqrt(2.0 / float(self.num_features))

    @property
    def feature_dim(self) -> int:
        return self.num_features + (1 if self.include_bias else 0)

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[None, :]
        if X_arr.shape[1] != self.input_dim:
            raise ValueError(f"Expected input dim {self.input_dim}, got {X_arr.shape[1]}")
        proj = X_arr @ self.omega.T + self.bias[None, :]
        feats = self._scale * np.cos(proj)
        if self.include_bias:
            feats = np.concatenate([feats, np.ones((X_arr.shape[0], 1), dtype=np.float64)], axis=1)
        return feats


class DomainPriorFeatureMap(FeatureMap):
    """Learnable affine domain prior f_prior(x) = A * pi(x) + B (Eq. 8).

    Exposes [pi(x), 1] as linear features so that (A, B) are inferred jointly inside the
    exact Bayesian linear posterior.
    """

    def __init__(
        self,
        prior_fn: Callable[[np.ndarray], np.ndarray],
        prior_dim: int = 1,
        prior_weight_var: float = 4.0,
        bias_var: float = 4.0,
    ) -> None:
        self.prior_fn = prior_fn
        self.prior_dim = int(prior_dim)
        self.prior_weight_var = float(prior_weight_var)
        self.bias_var = float(bias_var)

    @property
    def feature_dim(self) -> int:
        return self.prior_dim + 1

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr[None, :]
        pi_vals = np.asarray(self.prior_fn(X_arr), dtype=np.float64)
        if pi_vals.ndim == 1:
            pi_vals = pi_vals[:, None]
        if pi_vals.shape != (X_arr.shape[0], self.prior_dim):
            raise ValueError(
                f"prior_fn output shape {pi_vals.shape} does not match expected "
                f"({X_arr.shape[0]}, {self.prior_dim})"
            )
        ones = np.ones((X_arr.shape[0], 1), dtype=np.float64)
        return np.concatenate([pi_vals, ones], axis=1)

    def prior_variances(self, base_var: float = 1.0) -> np.ndarray:
        variances = np.full(self.feature_dim, self.prior_weight_var, dtype=np.float64)
        variances[-1] = self.bias_var
        return variances


class CompositeFeatureMap(FeatureMap):
    """Concatenates multiple FeatureMaps (e.g., Psi_m o P + RFF + learnable domain prior)."""

    def __init__(
        self,
        maps: Sequence[FeatureMap],
        block_prior_vars: Optional[Sequence[Optional[float]]] = None,
    ) -> None:
        if len(maps) == 0:
            raise ValueError("CompositeFeatureMap requires at least one FeatureMap.")
        self.maps: List[FeatureMap] = list(maps)
        if block_prior_vars is not None and len(block_prior_vars) != len(self.maps):
            raise ValueError("block_prior_vars must match number of maps.")
        self.block_prior_vars = list(block_prior_vars) if block_prior_vars is not None else [None] * len(self.maps)

    @property
    def feature_dim(self) -> int:
        return sum(m.feature_dim for m in self.maps)

    def block_slices(self) -> List[slice]:
        slices: List[slice] = []
        offset = 0
        for m in self.maps:
            slices.append(slice(offset, offset + m.feature_dim))
            offset += m.feature_dim
        return slices

    def __call__(self, X: np.ndarray) -> np.ndarray:
        blocks = [m(X) for m in self.maps]
        return np.concatenate(blocks, axis=1)

    def prior_variances(self, base_var: float = 1.0) -> np.ndarray:
        parts: List[np.ndarray] = []
        for m, bv in zip(self.maps, self.block_prior_vars):
            if bv is None:
                parts.append(m.prior_variances(base_var))
            else:
                parts.append(np.full(m.feature_dim, float(bv), dtype=np.float64))
        return np.concatenate(parts, axis=0)


# ---------------------------------------------------------------------------
# Exact Bayesian Linear Posterior (Cholesky-stabilized) + LOO Hat-Matrix
# ---------------------------------------------------------------------------


@dataclass
class PosteriorState:
    mu: np.ndarray              # Posterior mean mu_t in R^p
    sigma: np.ndarray           # Posterior covariance Sigma_t in R^{p x p}
    chol: np.ndarray            # Lower-triangular Cholesky factor L_t: L_t L_t^T = Sigma_t
    precision_chol: np.ndarray  # Lower-triangular Cholesky factor R_t: R_t R_t^T = Sigma_t^{-1}
    noise_std: float
    num_obs: int


def _stable_cholesky(mat: np.ndarray, base_jitter: float = 1e-10) -> np.ndarray:
    """Compute lower-triangular Cholesky with progressive jitter fallback."""
    sym = 0.5 * (mat + mat.T)
    p = sym.shape[0]
    eye = np.eye(p, dtype=np.float64)
    for mult in (0.0, 1.0, 1e2, 1e4, 1e6, 1e8):
        try:
            return np.linalg.cholesky(sym + (base_jitter * mult) * eye)
        except np.linalg.LinAlgError:
            continue
    # Eigenvalue floor fallback for severely ill-conditioned inputs
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-8)
    repaired = (eigvecs * eigvals[None, :]) @ eigvecs.T
    return np.linalg.cholesky(0.5 * (repaired + repaired.T))


class BayesianLinearPosterior:
    """Exact Bayesian linear regression posterior with Cholesky stabilization.

    Prior:      w ~ N(mu_0, Sigma_0)
    Likelihood: y | Phi, w ~ N(Phi w, sigma^2 I)
    Posterior:  Sigma_t = (Sigma_0^{-1} + sigma^{-2} Phi^T Phi)^{-1}
                mu_t    = Sigma_t (Sigma_0^{-1} mu_0 + sigma^{-2} Phi^T y)
    """

    def __init__(
        self,
        feature_dim: int,
        noise_std: float = 0.1,
        prior_var: Optional[np.ndarray] = None,
        prior_mean: Optional[np.ndarray] = None,
        jitter: float = 1e-10,
    ) -> None:
        if feature_dim < 1:
            raise ValueError("feature_dim must be >= 1")
        if noise_std <= 0.0:
            raise ValueError("noise_std must be > 0")

        self.feature_dim = int(feature_dim)
        self.noise_std = float(noise_std)
        self.jitter = float(jitter)

        if prior_var is None:
            self.prior_var = np.ones(self.feature_dim, dtype=np.float64)
        else:
            pv = np.asarray(prior_var, dtype=np.float64)
            if pv.ndim == 0:
                self.prior_var = np.full(self.feature_dim, float(pv), dtype=np.float64)
            elif pv.shape == (self.feature_dim,):
                self.prior_var = pv.copy()
            else:
                raise ValueError(f"prior_var must be scalar or shape ({self.feature_dim},)")
        if np.any(self.prior_var <= 0.0):
            raise ValueError("All prior variances must be > 0")

        if prior_mean is None:
            self.prior_mean = np.zeros(self.feature_dim, dtype=np.float64)
        else:
            pm = np.asarray(prior_mean, dtype=np.float64)
            if pm.shape != (self.feature_dim,):
                raise ValueError(f"prior_mean must have shape ({self.feature_dim},)")
            self.prior_mean = pm.copy()

        self._prior_prec_diag = 1.0 / self.prior_var
        self.state: PosteriorState = self._prior_state()
        self._last_Phi: Optional[np.ndarray] = None
        self._last_y: Optional[np.ndarray] = None

    def _prior_state(self) -> PosteriorState:
        sigma = np.diag(self.prior_var)
        chol = np.diag(np.sqrt(self.prior_var))
        prec_chol = np.diag(np.sqrt(self._prior_prec_diag))
        return PosteriorState(
            mu=self.prior_mean.copy(),
            sigma=sigma,
            chol=chol,
            precision_chol=prec_chol,
            noise_std=self.noise_std,
            num_obs=0,
        )

    def fit(self, Phi: np.ndarray, y: np.ndarray) -> PosteriorState:
        """Compute exact posterior (mu_t, Sigma_t, L_t) from design matrix Phi and targets y."""
        Phi_arr = np.asarray(Phi, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)

        if Phi_arr.ndim != 2 or Phi_arr.shape[1] != self.feature_dim:
            raise ValueError(f"Phi must have shape (n, {self.feature_dim}), got {Phi_arr.shape}")
        if Phi_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("Phi and y must have the same number of rows")

        n = Phi_arr.shape[0]
        if n == 0:
            self.state = self._prior_state()
            self._last_Phi = Phi_arr
            self._last_y = y_arr
            return self.state

        inv_noise_var = 1.0 / (self.noise_std * self.noise_std)
        precision = inv_noise_var * (Phi_arr.T @ Phi_arr)
        precision[np.diag_indices(self.feature_dim)] += self._prior_prec_diag
        precision = 0.5 * (precision + precision.T)

        R_prec = _stable_cholesky(precision, base_jitter=self.jitter)

        rhs = inv_noise_var * (Phi_arr.T @ y_arr) + self._prior_prec_diag * self.prior_mean
        mu_t = np.linalg.solve(R_prec.T, np.linalg.solve(R_prec, rhs))

        # Solve R_prec @ L_inv = I -> Sigma_t = L_inv^T L_inv (guaranteed symmetric PSD).
        eye = np.eye(self.feature_dim, dtype=np.float64)
        L_inv = np.linalg.solve(R_prec, eye)
        sigma_t = L_inv.T @ L_inv
        sigma_t = 0.5 * (sigma_t + sigma_t.T)
        L_t = _stable_cholesky(sigma_t, base_jitter=self.jitter)

        self.state = PosteriorState(
            mu=mu_t,
            sigma=sigma_t,
            chol=L_t,
            precision_chol=R_prec,
            noise_std=self.noise_std,
            num_obs=n,
        )
        self._last_Phi = Phi_arr
        self._last_y = y_arr
        return self.state

    def predict(self, Phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return posterior predictive mean and latent variance for design matrix Phi."""
        Phi_arr = np.asarray(Phi, dtype=np.float64)
        if Phi_arr.ndim == 1:
            Phi_arr = Phi_arr[None, :]
        mean = Phi_arr @ self.state.mu
        proj = Phi_arr @ self.state.chol
        var = np.sum(proj * proj, axis=1)
        return mean, np.maximum(var, 0.0)

    def hat_diagonal(self, Phi: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute diagonal h_ii of the smoother/hat matrix H = sigma^{-2} Phi Sigma_t Phi^T."""
        Phi_use = self._last_Phi if Phi is None else np.asarray(Phi, dtype=np.float64)
        if Phi_use is None or Phi_use.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        proj = Phi_use @ self.state.chol
        inv_noise_var = 1.0 / (self.noise_std * self.noise_std)
        h_diag = inv_noise_var * np.sum(proj * proj, axis=1)
        return np.clip(h_diag, 0.0, 1.0 - 1e-12)

    def loo_residuals(
        self,
        Phi: Optional[np.ndarray] = None,
        y: Optional[np.ndarray] = None,
        min_denom: float = 1e-6,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Closed-form exact leave-one-out residuals r_loo_i = (y_i - y_hat_i) / (1 - h_ii).

        Exact by Sherman-Morrison for Bayesian linear regression with any SPD prior Sigma_0.
        Returns (r_loo, h_diag).
        """
        Phi_use = self._last_Phi if Phi is None else np.asarray(Phi, dtype=np.float64)
        y_use = self._last_y if y is None else np.asarray(y, dtype=np.float64).reshape(-1)
        if Phi_use is None or y_use is None or Phi_use.shape[0] == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

        y_hat = Phi_use @ self.state.mu
        h_diag = self.hat_diagonal(Phi_use)
        denom = np.maximum(1.0 - h_diag, min_denom)
        r_loo = (y_use - y_hat) / denom
        return r_loo, h_diag


# ---------------------------------------------------------------------------
# Novel Extensions: BOL-Adapt (LOO Inflation) & BOL-Div (QR + Antipodal Z)
# ---------------------------------------------------------------------------


def estimate_adaptive_inflation(
    posterior: BayesianLinearPosterior,
    Phi: Optional[np.ndarray] = None,
    y: Optional[np.ndarray] = None,
    c_min: float = 0.0,
    c_max: Optional[float] = None,
) -> Tuple[float, float, np.ndarray]:
    """Estimate round-level misspecification eps_hat_t and inflation c_t (Proposition 2).

    Uses closed-form LOO hat-matrix residuals:
        r_loo_i = (y_i - y_hat_i) / (1 - h_ii)
        eps_hat_t^2 = max(0, mean(r_loo^2) - sigma^2)
        c_t = max(0, (mean(r_loo^2) - sigma^2) / sigma^2) = eps_hat_t^2 / sigma^2

    Returns (c_t, eps_hat_t, r_loo).
    """
    r_loo, _ = posterior.loo_residuals(Phi=Phi, y=y)
    if r_loo.size == 0:
        return max(0.0, float(c_min)), 0.0, r_loo

    sigma_sq = posterior.noise_std * posterior.noise_std
    loo_mse = float(np.mean(r_loo * r_loo))
    excess_var = max(0.0, loo_mse - sigma_sq)
    eps_hat = math.sqrt(excess_var)
    c_t = max(float(c_min), excess_var / sigma_sq)
    if c_max is not None:
        c_t = min(c_t, float(c_max))
    return c_t, eps_hat, r_loo


def sample_orthogonal_antipodal_z(
    dim: int,
    batch_size: int,
    rng: np.random.Generator,
    match_antipodal_radii: bool = True,
) -> np.ndarray:
    """BOL-Div repulsive hypothesis sampler: QR orthogonalization + antipodal pairing.

    Generates Z in R^{dim x batch_size} such that:
    - Each column z_b has exact N(0, I_dim) marginal distribution (Haar-uniform direction
      on S^{dim-1} times independent chi_{dim} radius).
    - Consecutive pairs (2k, 2k+1) are exact antipodes (cosine similarity = -1).
    - Distinct pairs within each orthonormal block of size <= dim are strictly orthogonal
      (cosine similarity = 0).
    - Preserves O(1)-round decomposability since candidate scoring still only needs W_tilde.
    """
    if dim < 1 or batch_size < 1:
        raise ValueError("dim and batch_size must be >= 1")

    num_base = (batch_size + 1) // 2
    base_dirs = np.empty((dim, num_base), dtype=np.float64)

    col = 0
    while col < num_base:
        block = min(dim, num_base - col)
        G = rng.normal(0.0, 1.0, size=(dim, block))
        Q, R = np.linalg.qr(G, mode="reduced")
        # Mezzadri sign correction guarantees exact Haar distribution on Stiefel manifold.
        diag_signs = np.sign(np.diag(R))
        diag_signs[diag_signs == 0.0] = 1.0
        Q = Q * diag_signs[None, :]
        base_dirs[:, col : col + block] = Q
        col += block

    # Pair each orthonormal direction u_k with its antipode -u_k.
    dirs = np.empty((dim, batch_size), dtype=np.float64)
    radii = np.empty(batch_size, dtype=np.float64)
    base_radii = np.sqrt(rng.chisquare(df=dim, size=num_base))

    out_idx = 0
    for k in range(num_base):
        dirs[:, out_idx] = base_dirs[:, k]
        radii[out_idx] = base_radii[k]
        out_idx += 1
        if out_idx < batch_size:
            dirs[:, out_idx] = -base_dirs[:, k]
            if match_antipodal_radii:
                radii[out_idx] = base_radii[k]
            else:
                radii[out_idx] = math.sqrt(float(rng.chisquare(df=dim)))
            out_idx += 1

    return dirs * radii[None, :]


def pairwise_cosine_stats(vectors: np.ndarray) -> Dict[str, float]:
    """Compute pairwise cosine similarity statistics for columns of ``vectors`` (p x q)."""
    V = np.asarray(vectors, dtype=np.float64)
    q = V.shape[1]
    if q < 2:
        return {"mean_cosine": 0.0, "max_cosine": 0.0, "min_cosine": 0.0, "mean_angle_deg": 0.0}
    norms = np.linalg.norm(V, axis=0, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    U = V / norms
    gram = np.clip(U.T @ U, -1.0, 1.0)
    iu = np.triu_indices(q, k=1)
    cos_vals = gram[iu]
    angles = np.degrees(np.arccos(cos_vals))
    return {
        "mean_cosine": float(np.mean(cos_vals)),
        "max_cosine": float(np.max(cos_vals)),
        "min_cosine": float(np.min(cos_vals)),
        "mean_angle_deg": float(np.mean(angles)),
    }


# ---------------------------------------------------------------------------
# Decomposable Batch Construction (Algorithm 1, Eqs. 16-19)
# ---------------------------------------------------------------------------


def build_weight_hypotheses(
    state: PosteriorState,
    batch_size: int,
    inflation_c: float,
    Z: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct inflated posterior weight hypotheses (Eqs. 16-17).

    tau_{t,b}^2 = 1 + c * b,  for b = 0, ..., q-1
    w_tilde_{t,b} = mu_t + tau_{t,b} * L_t * z_{t,b}
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if inflation_c < 0.0:
        raise ValueError("inflation_c must be >= 0")

    b_idx = np.arange(batch_size, dtype=np.float64)
    taus = np.sqrt(1.0 + float(inflation_c) * b_idx)  # shape (q,)
    perturb = state.chol @ Z  # (p, q)
    W_tilde = state.mu[:, None] + perturb * taus[None, :]
    return W_tilde, taus


def top_k_indices_per_column(
    scores: np.ndarray,
    k: int,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract top-k candidate indices and scores for each hypothesis column in O(N + k log k)."""
    n_cand, q = scores.shape
    if valid_mask is not None:
        masked = np.where(valid_mask[:, None], scores, -np.inf)
        n_valid = int(np.sum(valid_mask))
    else:
        masked = scores
        n_valid = n_cand

    k_eff = min(int(k), n_valid)
    if k_eff <= 0:
        return np.empty((0, q), dtype=np.int64), np.empty((0, q), dtype=np.float64)

    top_idx = np.empty((k_eff, q), dtype=np.int64)
    top_scores = np.empty((k_eff, q), dtype=np.float64)

    for b in range(q):
        col = masked[:, b]
        if k_eff < n_cand:
            part = np.argpartition(-col, k_eff - 1)[:k_eff]
            # Deterministic tie-breaking by ascending candidate index
            order = np.lexsort((part, -col[part]))
            chosen = part[order]
        else:
            all_idx = np.arange(n_cand, dtype=np.int64)
            order = np.lexsort((all_idx, -col))
            chosen = all_idx[order][:k_eff]
        top_idx[:, b] = chosen
        top_scores[:, b] = col[chosen]

    return top_idx, top_scores


def round_robin_merge(ranked_lists: np.ndarray, batch_size: int) -> np.ndarray:
    """Algorithm 1 round-robin duplicate-free merge across hypothesis rankings (Eq. 19).

    ``ranked_lists`` has shape (k, q) where column b lists top-k global candidate IDs
    for hypothesis b in descending score order.
    """
    k, q = ranked_lists.shape
    target = min(int(batch_size), int(np.unique(ranked_lists).size))
    selected: List[int] = []
    seen = set()
    ptrs = [0] * q

    while len(selected) < target:
        progressed = False
        for b in range(q):
            if len(selected) >= target:
                break
            while ptrs[b] < k and int(ranked_lists[ptrs[b], b]) in seen:
                ptrs[b] += 1
            if ptrs[b] < k:
                cand = int(ranked_lists[ptrs[b], b])
                ptrs[b] += 1
                seen.add(cand)
                selected.append(cand)
                progressed = True
        if not progressed:
            break

    return np.asarray(selected, dtype=np.int64)


def select_batch_decomposable(
    Phi_cand: np.ndarray,
    W_tilde: np.ndarray,
    batch_size: int,
    observed_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Monolithic Algorithm 1 batch selection given precomputed candidate features and W_tilde."""
    scores = Phi_cand @ W_tilde  # (N, q)
    valid_mask = None if observed_mask is None else ~np.asarray(observed_mask, dtype=bool)
    top_idx, _ = top_k_indices_per_column(scores, k=batch_size, valid_mask=valid_mask)
    return round_robin_merge(top_idx, batch_size=batch_size)


def select_batch_distributed(
    shards: Sequence[Tuple[np.ndarray, np.ndarray]],
    W_tilde: np.ndarray,
    batch_size: int,
    observed_ids: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Exact sharded/distributed Algorithm 1 execution (O(q^2) communication per worker).

    Each shard is ``(global_ids, Phi_shard)``. Each worker independently scores its local
    shard using ``W_tilde`` and returns only its top-q ``(global_id, score)`` pairs per
    hypothesis. The coordinator merges the shard top-q lists and executes round-robin merge,
    producing the EXACT same batch as ``select_batch_decomposable`` on the full pool.
    """
    q = W_tilde.shape[1]
    obs_set = set(int(i) for i in observed_ids) if observed_ids is not None else set()

    merged_ids_per_col: List[List[np.ndarray]] = [[] for _ in range(q)]
    merged_scores_per_col: List[List[np.ndarray]] = [[] for _ in range(q)]

    for global_ids, Phi_shard in shards:
        gid = np.asarray(global_ids, dtype=np.int64)
        if gid.size == 0:
            continue
        valid_mask = np.array([int(i) not in obs_set for i in gid], dtype=bool)
        if not np.any(valid_mask):
            continue
        scores = Phi_shard @ W_tilde
        local_idx, local_scores = top_k_indices_per_column(scores, k=batch_size, valid_mask=valid_mask)
        if local_idx.shape[0] == 0:
            continue
        for b in range(q):
            merged_ids_per_col[b].append(gid[local_idx[:, b]])
            merged_scores_per_col[b].append(local_scores[:, b])

    if not merged_ids_per_col[0]:
        return np.empty(0, dtype=np.int64)

    # Coordinator reduces worker top-q proposals into global top-q per hypothesis.
    k_eff = min(batch_size, sum(arr.size for arr in merged_ids_per_col[0]))
    global_ranked = np.empty((k_eff, q), dtype=np.int64)
    for b in range(q):
        all_ids = np.concatenate(merged_ids_per_col[b], axis=0)
        all_scores = np.concatenate(merged_scores_per_col[b], axis=0)
        order = np.lexsort((all_ids, -all_scores))[:k_eff]
        global_ranked[:, b] = all_ids[order]

    return round_robin_merge(global_ranked, batch_size=batch_size)


# ---------------------------------------------------------------------------
# High-Level Optimizers: Vanilla BOL, BOL-Adapt, BOL-Div, GP-BO, Random
# ---------------------------------------------------------------------------


class BaseBatchOptimizer(ABC):
    """Common interface for parallel candidate-pool Bayesian optimizers."""

    name: str = "Base"

    @abstractmethod
    def fit(self, X_obs: np.ndarray, y_obs: np.ndarray) -> None:
        raise NotImplementedError

    @abstractmethod
    def select_batch(
        self,
        X_cand: np.ndarray,
        batch_size: int,
        observed_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        raise NotImplementedError


class VanillaBOL(BaseBatchOptimizer):
    """Standard BOL optimizer (Algorithm 1) with fixed inflation factor c."""

    def __init__(
        self,
        feature_map: FeatureMap,
        noise_std: float = 0.1,
        prior_var: float = 1.0,
        inflation_c: float = 1.0,
        seed: int = 0,
        name: str = "Vanilla BOL",
    ) -> None:
        self.name = name
        self.feature_map = feature_map
        self.inflation_c = float(inflation_c)
        self.rng = np.random.default_rng(seed)
        pv = feature_map.prior_variances(prior_var)
        self.posterior = BayesianLinearPosterior(
            feature_dim=feature_map.feature_dim,
            noise_std=noise_std,
            prior_var=pv,
        )
        self._cached_pool_id: Optional[int] = None
        self._cached_pool_shape: Optional[Tuple[int, int]] = None
        self._cached_Phi_cand: Optional[np.ndarray] = None
        self.c_history: List[float] = []
        self.last_W_tilde: Optional[np.ndarray] = None
        self.last_Z: Optional[np.ndarray] = None

    def _featurize_pool(self, X_cand: np.ndarray) -> np.ndarray:
        pool_id = id(X_cand)
        pool_shape = (int(X_cand.shape[0]), int(X_cand.shape[1]))
        if (
            self._cached_Phi_cand is not None
            and self._cached_pool_id == pool_id
            and self._cached_pool_shape == pool_shape
        ):
            return self._cached_Phi_cand
        Phi_cand = self.feature_map(X_cand)
        self._cached_pool_id = pool_id
        self._cached_pool_shape = pool_shape
        self._cached_Phi_cand = Phi_cand
        return Phi_cand

    def clear_pool_cache(self) -> None:
        self._cached_pool_id = None
        self._cached_pool_shape = None
        self._cached_Phi_cand = None

    def fit(self, X_obs: np.ndarray, y_obs: np.ndarray) -> None:
        Phi_obs = self.feature_map(X_obs)
        self.posterior.fit(Phi_obs, y_obs)

    def _get_inflation_c(self) -> float:
        return self.inflation_c

    def _sample_Z(self, batch_size: int) -> np.ndarray:
        return self.rng.normal(0.0, 1.0, size=(self.feature_map.feature_dim, batch_size))

    def select_batch(
        self,
        X_cand: np.ndarray,
        batch_size: int,
        observed_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        Phi_cand = self._featurize_pool(X_cand)
        c_t = self._get_inflation_c()
        self.c_history.append(c_t)
        Z = self._sample_Z(batch_size)
        W_tilde, _ = build_weight_hypotheses(self.posterior.state, batch_size, c_t, Z)
        self.last_Z = Z
        self.last_W_tilde = W_tilde
        return select_batch_decomposable(Phi_cand, W_tilde, batch_size, observed_mask=observed_mask)


class BOLAdapt(VanillaBOL):
    """Novel Extension (a): Online Misspecification-Adaptive Inflation (Appendix E / Prop. 2).

    Estimates round-level surrogate approximation error eps_hat_t online from closed-form
    leave-one-out hat-matrix residuals r_loo_i = (y_i - y_hat_i) / (1 - h_ii) and sets
        c_t = max(0, (mean(r_loo^2) - sigma^2) / sigma^2).
    """

    def __init__(
        self,
        feature_map: FeatureMap,
        noise_std: float = 0.1,
        prior_var: float = 1.0,
        c_fallback: float = 1.0,
        c_max: Optional[float] = None,
        seed: int = 0,
        name: str = "BOL-Adapt",
    ) -> None:
        super().__init__(
            feature_map=feature_map,
            noise_std=noise_std,
            prior_var=prior_var,
            inflation_c=c_fallback,
            seed=seed,
            name=name,
        )
        self.c_fallback = float(c_fallback)
        self.c_max = None if c_max is None else float(c_max)
        self.eps_hat_history: List[float] = []
        self.last_loo_residuals: Optional[np.ndarray] = None

    def _get_inflation_c(self) -> float:
        if self.posterior.state.num_obs < 2:
            self.eps_hat_history.append(0.0)
            self.last_loo_residuals = np.empty(0, dtype=np.float64)
            return self.c_fallback
        c_t, eps_hat, r_loo = estimate_adaptive_inflation(
            self.posterior,
            c_min=0.0,
            c_max=self.c_max,
        )
        self.eps_hat_history.append(eps_hat)
        self.last_loo_residuals = r_loo
        return c_t


class BOLDiv(VanillaBOL):
    """Novel Extension (b): Repulsive / Orthogonalized Weight-Hypothesis Sampling (Appendix E).

    Applies QR orthogonalization (Mezzadri Haar-corrected) + antipodal pairing on batch
    draws Z to maximize angular coverage across the posterior ellipsoid while preserving
    O(1)-round decomposability.
    """

    def __init__(
        self,
        feature_map: FeatureMap,
        noise_std: float = 0.1,
        prior_var: float = 1.0,
        inflation_c: float = 1.0,
        adaptive_inflation: bool = False,
        c_max: Optional[float] = None,
        match_antipodal_radii: bool = True,
        seed: int = 0,
        name: str = "BOL-Div",
    ) -> None:
        super().__init__(
            feature_map=feature_map,
            noise_std=noise_std,
            prior_var=prior_var,
            inflation_c=inflation_c,
            seed=seed,
            name=name,
        )
        self.adaptive_inflation = bool(adaptive_inflation)
        self.c_max = None if c_max is None else float(c_max)
        self.match_antipodal_radii = bool(match_antipodal_radii)
        self.eps_hat_history: List[float] = []
        self.last_loo_residuals: Optional[np.ndarray] = None
        self.last_cosine_stats: Optional[Dict[str, float]] = None

    def _get_inflation_c(self) -> float:
        if not self.adaptive_inflation or self.posterior.state.num_obs < 2:
            return self.inflation_c
        c_t, eps_hat, r_loo = estimate_adaptive_inflation(self.posterior, c_min=0.0, c_max=self.c_max)
        self.eps_hat_history.append(eps_hat)
        self.last_loo_residuals = r_loo
        return c_t

    def _sample_Z(self, batch_size: int) -> np.ndarray:
        Z = sample_orthogonal_antipodal_z(
            dim=self.feature_map.feature_dim,
            batch_size=batch_size,
            rng=self.rng,
            match_antipodal_radii=self.match_antipodal_radii,
        )
        self.last_cosine_stats = pairwise_cosine_stats(Z)
        return Z


class BOLAdaptDiv(BOLDiv):
    """Combined Extension: Online LOO Adaptive Inflation + Antithetic Haar-QR Diversity.

    Pairs BOL-Adapt's exact leave-one-out hat-matrix misspecification estimator (Prop. 2)
    with BOL-Div's Mezzadri Haar-QR orthogonal + antipodal hypothesis sampling, using a
    symmetric antithetic pair inflation schedule:
        tau_{t, 2k}^2 = tau_{t, 2k+1}^2 = 1 + c_t * k   for k = 0, ..., ceil(q/2) - 1.
    Matching the inflation radius across each antipodal pair (+z_k, -z_k) guarantees exact
    zero-drift centering (mean(W_tilde) == mu_t for even q) while keeping O(1)-round
    decomposability across distributed candidate shards.
    """

    def __init__(
        self,
        feature_map: FeatureMap,
        noise_std: float = 0.1,
        prior_var: float = 1.0,
        c_fallback: float = 0.5,
        c_max: Optional[float] = None,
        match_antipodal_radii: bool = True,
        seed: int = 0,
        name: str = "BOL-AdaptDiv",
    ) -> None:
        super().__init__(
            feature_map=feature_map,
            noise_std=noise_std,
            prior_var=prior_var,
            inflation_c=c_fallback,
            adaptive_inflation=True,
            c_max=c_max,
            match_antipodal_radii=match_antipodal_radii,
            seed=seed,
            name=name,
        )
        self.c_fallback = float(c_fallback)
        self.last_loo_residuals: Optional[np.ndarray] = None

    def _get_inflation_c(self) -> float:
        if self.posterior.state.num_obs < 2:
            self.eps_hat_history.append(0.0)
            self.last_loo_residuals = np.empty(0, dtype=np.float64)
            return self.c_fallback
        c_t, eps_hat, r_loo = estimate_adaptive_inflation(self.posterior, c_min=0.0, c_max=self.c_max)
        self.eps_hat_history.append(eps_hat)
        self.last_loo_residuals = r_loo
        return c_t

    def select_batch(
        self,
        X_cand: np.ndarray,
        batch_size: int,
        observed_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        Phi_cand = self._featurize_pool(X_cand)
        c_t = self._get_inflation_c()
        self.c_history.append(c_t)
        Z = self._sample_Z(batch_size)
        pair_idx = np.arange(batch_size, dtype=np.float64) // 2.0
        taus = np.sqrt(1.0 + float(c_t) * pair_idx)
        W_tilde = self.posterior.state.mu[:, None] + (self.posterior.state.chol @ Z) * taus[None, :]
        self.last_Z = Z
        self.last_W_tilde = W_tilde
        return select_batch_decomposable(Phi_cand, W_tilde, batch_size, observed_mask=observed_mask)


class KrigingBelieverGPBO(BaseBatchOptimizer):
    """Clean NumPy/SciPy Sequential Kriging-Believer GP-BO baseline (RBF kernel + UCB).

    Uses incremental rank-1 Cholesky updates inside each batch of size q so the timing
    comparison is against a well-implemented exact GP baseline.
    """

    def __init__(
        self,
        lengthscale: float = 1.0,
        signal_var: float = 1.0,
        noise_std: float = 0.1,
        beta: float = 2.0,
        jitter: float = 1e-6,
        name: str = "GP-BO (Kriging Believer)",
    ) -> None:
        self.name = name
        self.lengthscale = float(lengthscale)
        self.signal_var = float(signal_var)
        self.noise_std = float(noise_std)
        self.beta = float(beta)
        self.jitter = float(jitter)

        self._X_obs: Optional[np.ndarray] = None
        self._y_obs: Optional[np.ndarray] = None
        self._L: Optional[np.ndarray] = None
        self._y_mean: float = 0.0

    def _rbf_kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        a_sq = np.sum(A * A, axis=1, keepdims=True)
        b_sq = np.sum(B * B, axis=1, keepdims=True).T
        dist_sq = np.maximum(a_sq + b_sq - 2.0 * (A @ B.T), 0.0)
        return self.signal_var * np.exp(-0.5 * dist_sq / (self.lengthscale * self.lengthscale))

    def _rbf_vector(self, A: np.ndarray, x: np.ndarray) -> np.ndarray:
        diff = A - x[None, :]
        dist_sq = np.sum(diff * diff, axis=1)
        return self.signal_var * np.exp(-0.5 * dist_sq / (self.lengthscale * self.lengthscale))

    def fit(self, X_obs: np.ndarray, y_obs: np.ndarray) -> None:
        X_arr = np.asarray(X_obs, dtype=np.float64)
        y_arr = np.asarray(y_obs, dtype=np.float64).reshape(-1)
        self._X_obs = X_arr.copy()
        self._y_mean = float(np.mean(y_arr)) if y_arr.size > 0 else 0.0
        self._y_obs = (y_arr - self._y_mean).copy()

        n = X_arr.shape[0]
        if n == 0:
            self._L = np.empty((0, 0), dtype=np.float64)
            return

        K = self._rbf_kernel(X_arr, X_arr)
        K[np.diag_indices(n)] += self.noise_std * self.noise_std + self.jitter
        self._L = _stable_cholesky(K, base_jitter=self.jitter)

    def select_batch(
        self,
        X_cand: np.ndarray,
        batch_size: int,
        observed_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if self._X_obs is None or self._y_obs is None or self._L is None:
            raise RuntimeError("Call fit() before select_batch().")

        X_c = np.asarray(X_cand, dtype=np.float64)
        n_cand = X_c.shape[0]
        available = np.ones(n_cand, dtype=bool) if observed_mask is None else ~np.asarray(observed_mask, dtype=bool).copy()
        k_eff = min(int(batch_size), int(np.sum(available)))
        if k_eff == 0:
            return np.empty(0, dtype=np.int64)

        n0 = self._X_obs.shape[0]
        max_n = n0 + k_eff

        # Preallocate buffers for incremental Kriging-Believer updates
        X_aug = np.empty((max_n, X_c.shape[1]), dtype=np.float64)
        y_aug = np.empty(max_n, dtype=np.float64)
        L_aug = np.zeros((max_n, max_n), dtype=np.float64)
        V_aug = np.empty((max_n, n_cand), dtype=np.float64)  # V = L^{-1} K_{X, cand}

        if n0 > 0:
            X_aug[:n0] = self._X_obs
            y_aug[:n0] = self._y_obs
            L_aug[:n0, :n0] = self._L
            K_xc = self._rbf_kernel(self._X_obs, X_c)
            V_aug[:n0, :] = np.linalg.solve(self._L, K_xc)

        selected: List[int] = []
        n_curr = n0
        diag_val = self.signal_var + self.noise_std * self.noise_std + self.jitter

        for _ in range(k_eff):
            if n_curr == 0:
                mean = np.zeros(n_cand, dtype=np.float64)
                var = np.full(n_cand, self.signal_var, dtype=np.float64)
            else:
                L_cur = L_aug[:n_curr, :n_curr]
                V_cur = V_aug[:n_curr, :]
                z_y = np.linalg.solve(L_cur, y_aug[:n_curr])
                mean = V_cur.T @ z_y
                var = np.maximum(self.signal_var - np.sum(V_cur * V_cur, axis=0), 0.0)

            ucb = mean + self.beta * np.sqrt(var)
            ucb[~available] = -np.inf
            best_idx = int(np.argmax(ucb))
            selected.append(best_idx)
            available[best_idx] = False

            # Kriging Believer hallucination: observe y_halluc = posterior mean at x_best
            x_new = X_c[best_idx]
            y_halluc = float(mean[best_idx])
            k_new_cand = self._rbf_vector(X_c, x_new)

            if n_curr == 0:
                l_diag = math.sqrt(diag_val)
                L_aug[0, 0] = l_diag
                V_aug[0, :] = k_new_cand / l_diag
            else:
                k_prev = self._rbf_vector(X_aug[:n_curr], x_new)
                l_row = np.linalg.solve(L_aug[:n_curr, :n_curr], k_prev)
                rem = max(diag_val - float(np.dot(l_row, l_row)), self.jitter)
                l_diag = math.sqrt(rem)
                L_aug[n_curr, :n_curr] = l_row
                L_aug[n_curr, n_curr] = l_diag
                # Incremental row of V = L^{-1} K_{X, cand}
                V_aug[n_curr, :] = (k_new_cand - l_row @ V_aug[:n_curr, :]) / l_diag

            X_aug[n_curr] = x_new
            y_aug[n_curr] = y_halluc
            n_curr += 1

        return np.asarray(selected, dtype=np.int64)


class RandomSearchOptimizer(BaseBatchOptimizer):
    """Uniform random batch selection baseline."""

    def __init__(self, seed: int = 0, name: str = "Random Search") -> None:
        self.name = name
        self.rng = np.random.default_rng(seed)

    def fit(self, X_obs: np.ndarray, y_obs: np.ndarray) -> None:
        return None

    def select_batch(
        self,
        X_cand: np.ndarray,
        batch_size: int,
        observed_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        n_cand = X_cand.shape[0]
        if observed_mask is None:
            avail = np.arange(n_cand, dtype=np.int64)
        else:
            avail = np.flatnonzero(~np.asarray(observed_mask, dtype=bool))
        k_eff = min(int(batch_size), int(avail.size))
        if k_eff == 0:
            return np.empty(0, dtype=np.int64)
        chosen = self.rng.choice(avail, size=k_eff, replace=False)
        return np.asarray(chosen, dtype=np.int64)
