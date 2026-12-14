from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from .bol import (
    BOLAdapt,
    BOLAdaptDiv,
    BOLDiv,
    CompositeFeatureMap,
    DomainPriorFeatureMap,
    FeatureMap,
    RandomFourierFeatureMap,
    StereographicPolyFeatureMap,
    VanillaBOL,
    pairwise_cosine_stats,
)


def _mean_pairwise_l2(X: np.ndarray) -> float:
    q = X.shape[0]
    if q < 2:
        return 0.0
    diff = X[:, None, :] - X[None, :, :]
    dists = np.linalg.norm(diff, axis=2)
    iu = np.triu_indices(q, k=1)
    return float(np.mean(dists[iu]))


@dataclass
class BatchRecommendation:
    """Result returned by ``BOLOptimizer.ask()``."""

    indices: np.ndarray
    scores: np.ndarray
    c_t: float
    diversity: float
    predictive_std: Optional[np.ndarray] = None
    eps_hat: float = 0.0
    mean_hyp_angle_deg: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "indices": [int(i) for i in self.indices.tolist()],
            "scores": [float(s) for s in self.scores.tolist()],
            "c_t": float(self.c_t),
            "diversity": float(self.diversity),
            "eps_hat": float(self.eps_hat),
            "mean_hyp_angle_deg": float(self.mean_hyp_angle_deg),
        }
        if self.predictive_std is not None:
            out["predictive_std"] = [float(s) for s in self.predictive_std.tolist()]
        return out


class BOLOptimizer:
    """User-facing Ask/Tell Bayesian Optimization Layer (BOL) interface.

    Supports:
    - ``feature_map``: ``"rff"`` (Eq. 7), ``"poly"`` (Eqs. 5-6), or a custom ``FeatureMap``.
    - ``variant``: ``"vanilla"``, ``"adapt"``, ``"div"``, or ``"adapt_div"`` (default).
    - Optional learnable domain prior ``prior_fn`` (Eq. 8: ``A * pi(x) + B``).
    - Incremental ``.fit(X, y)`` / ``.tell(X_new, y_new)`` / ``.ask(X_candidates, batch_size=q)``.
    """

    VALID_VARIANTS = ("vanilla", "adapt", "div", "adapt_div")
    VALID_FEATURE_MAPS = ("rff", "poly")

    def __init__(
        self,
        feature_map: Union[str, FeatureMap] = "rff",
        variant: str = "adapt_div",
        noise_std: float = 0.15,
        prior_var: float = 1.0,
        inflation_c: float = 0.5,
        c_max: Optional[float] = None,
        num_features: int = 256,
        lengthscale: float = 1.5,
        kernel: str = "rbf",
        include_bias: bool = True,
        poly_degree: int = 2,
        poly_scale: float = 1.5,
        poly_degree_decay: float = 0.5,
        prior_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        prior_weight_var: float = 2.0,
        seed: int = 0,
    ) -> None:
        if isinstance(feature_map, str):
            fmap_key = feature_map.lower()
            if fmap_key not in self.VALID_FEATURE_MAPS:
                raise ValueError(
                    f"Unsupported feature_map '{feature_map}'. Use one of {self.VALID_FEATURE_MAPS} or a FeatureMap."
                )
            self._fmap_spec: Union[str, FeatureMap] = fmap_key
        elif isinstance(feature_map, FeatureMap):
            self._fmap_spec = feature_map
        else:
            raise TypeError("feature_map must be 'rff', 'poly', or a FeatureMap instance.")

        var_key = variant.lower()
        if var_key not in self.VALID_VARIANTS:
            raise ValueError(f"Unsupported variant '{variant}'. Use one of {self.VALID_VARIANTS}.")

        self.variant = var_key
        self.noise_std = float(noise_std)
        self.prior_var = float(prior_var)
        self.inflation_c = float(inflation_c)
        self.c_max = None if c_max is None else float(c_max)
        self.num_features = int(num_features)
        self.lengthscale = float(lengthscale)
        self.kernel = str(kernel)
        self.include_bias = bool(include_bias)
        self.poly_degree = int(poly_degree)
        self.poly_scale = float(poly_scale)
        self.poly_degree_decay = float(poly_degree_decay)
        self.prior_fn = prior_fn
        self.prior_weight_var = float(prior_weight_var)
        self.seed = int(seed)

        self._input_dim: Optional[int] = None
        self._feature_map: Optional[FeatureMap] = None
        self._backend: Optional[VanillaBOL] = None
        self._X_obs: Optional[np.ndarray] = None
        self._y_obs: Optional[np.ndarray] = None

    def _ensure_initialized(self, input_dim: int) -> VanillaBOL:
        if self._backend is not None:
            if self._input_dim is not None and input_dim != self._input_dim:
                raise ValueError(f"Expected input dimension {self._input_dim}, got {input_dim}.")
            return self._backend

        self._input_dim = int(input_dim)
        if isinstance(self._fmap_spec, FeatureMap):
            base_map = self._fmap_spec
        elif self._fmap_spec == "rff":
            base_map = RandomFourierFeatureMap(
                input_dim=self._input_dim,
                num_features=self.num_features,
                lengthscale=self.lengthscale,
                kernel=self.kernel,
                include_bias=self.include_bias,
                seed=self.seed + 17,
            )
        else:
            base_map = StereographicPolyFeatureMap(
                input_dim=self._input_dim,
                degree=self.poly_degree,
                scale=self.poly_scale,
                degree_decay=self.poly_degree_decay,
            )

        if self.prior_fn is not None:
            fmap: FeatureMap = CompositeFeatureMap(
                maps=[
                    base_map,
                    DomainPriorFeatureMap(
                        prior_fn=self.prior_fn,
                        prior_dim=1,
                        prior_weight_var=self.prior_weight_var,
                        bias_var=self.prior_weight_var,
                    ),
                ]
            )
        else:
            fmap = base_map

        self._feature_map = fmap
        if self.variant == "vanilla":
            self._backend = VanillaBOL(
                feature_map=fmap,
                noise_std=self.noise_std,
                prior_var=self.prior_var,
                inflation_c=self.inflation_c,
                seed=self.seed,
            )
        elif self.variant == "adapt":
            self._backend = BOLAdapt(
                feature_map=fmap,
                noise_std=self.noise_std,
                prior_var=self.prior_var,
                c_fallback=self.inflation_c,
                c_max=self.c_max,
                seed=self.seed,
            )
        elif self.variant == "div":
            self._backend = BOLDiv(
                feature_map=fmap,
                noise_std=self.noise_std,
                prior_var=self.prior_var,
                inflation_c=self.inflation_c,
                seed=self.seed,
            )
        else:
            self._backend = BOLAdaptDiv(
                feature_map=fmap,
                noise_std=self.noise_std,
                prior_var=self.prior_var,
                c_fallback=self.inflation_c,
                c_max=self.c_max,
                seed=self.seed,
            )
        return self._backend

    @staticmethod
    def _coerce_2d(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (n, d), got shape {arr.shape}")
        return arr

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BOLOptimizer":
        """Replace observed dataset with (X, y) and compute exact Bayesian linear posterior."""
        X_arr = self._coerce_2d(X)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"X has {X_arr.shape[0]} rows but y has {y_arr.shape[0]} entries.")

        backend = self._ensure_initialized(X_arr.shape[1])
        self._X_obs = X_arr.copy()
        self._y_obs = y_arr.copy()
        backend.fit(self._X_obs, self._y_obs)
        return self

    def tell(self, X_new: np.ndarray, y_new: np.ndarray) -> "BOLOptimizer":
        """Append new observations (X_new, y_new) and update the exact posterior."""
        X_arr = self._coerce_2d(X_new)
        y_arr = np.asarray(y_new, dtype=np.float64).reshape(-1)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"X_new has {X_arr.shape[0]} rows but y_new has {y_arr.shape[0]} entries.")

        if self._X_obs is None or self._y_obs is None or self._X_obs.shape[0] == 0:
            return self.fit(X_arr, y_arr)

        if X_arr.shape[1] != self._X_obs.shape[1]:
            raise ValueError(
                f"X_new dimension {X_arr.shape[1]} does not match observed dimension {self._X_obs.shape[1]}."
            )

        X_all = np.vstack([self._X_obs, X_arr])
        y_all = np.concatenate([self._y_obs, y_arr])
        return self.fit(X_all, y_all)

    def _infer_observed_mask(self, X_candidates: np.ndarray, tol: float = 1e-12) -> Optional[np.ndarray]:
        if self._X_obs is None or self._X_obs.shape[0] == 0:
            return None
        # Compute squared distance between candidates and observed points in vectorized form
        a_sq = np.sum(X_candidates * X_candidates, axis=1, keepdims=True)
        b_sq = np.sum(self._X_obs * self._X_obs, axis=1, keepdims=True).T
        dist_sq = np.maximum(a_sq + b_sq - 2.0 * (X_candidates @ self._X_obs.T), 0.0)
        min_dist_sq = np.min(dist_sq, axis=1)
        return min_dist_sq <= tol

    def ask(
        self,
        X_candidates: np.ndarray,
        batch_size: int = 8,
        observed_mask: Optional[np.ndarray] = None,
        exclude_observed: bool = True,
    ) -> BatchRecommendation:
        """Select a duplicate-free parallel batch of size ``batch_size`` from ``X_candidates``."""
        X_cand = self._coerce_2d(X_candidates)
        backend = self._ensure_initialized(X_cand.shape[1])

        mask = observed_mask
        if mask is None and exclude_observed:
            mask = self._infer_observed_mask(X_cand)

        indices = backend.select_batch(X_cand, batch_size=batch_size, observed_mask=mask)

        # Evaluate posterior predictive mean and std at the recommended candidates
        if indices.size > 0:
            Phi_sel = backend.feature_map(X_cand[indices])
            scores, var = backend.posterior.predict(Phi_sel)
            pred_std = np.sqrt(np.maximum(var, 0.0))
            diversity = _mean_pairwise_l2(X_cand[indices])
        else:
            scores = np.empty(0, dtype=np.float64)
            pred_std = np.empty(0, dtype=np.float64)
            diversity = 0.0

        c_t = float(backend.c_history[-1]) if backend.c_history else float(self.inflation_c)
        eps_hat = 0.0
        if isinstance(backend, (BOLAdapt, BOLDiv)) and backend.eps_hat_history:
            eps_hat = float(backend.eps_hat_history[-1])

        mean_angle = 0.0
        if backend.last_Z is not None and backend.last_Z.shape[1] >= 2:
            mean_angle = float(pairwise_cosine_stats(backend.last_Z)["mean_angle_deg"])

        return BatchRecommendation(
            indices=indices,
            scores=scores,
            c_t=c_t,
            diversity=diversity,
            predictive_std=pred_std,
            eps_hat=eps_hat,
            mean_hyp_angle_deg=mean_angle,
        )

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return posterior predictive (mean, std) for input matrix X."""
        X_arr = self._coerce_2d(X)
        backend = self._ensure_initialized(X_arr.shape[1])
        Phi = backend.feature_map(X_arr)
        mean, var = backend.posterior.predict(Phi)
        return mean, np.sqrt(np.maximum(var, 0.0))

    @property
    def n_observations(self) -> int:
        return 0 if self._y_obs is None else int(self._y_obs.size)

    @property
    def best_observed(self) -> Optional[Tuple[np.ndarray, float]]:
        if self._X_obs is None or self._y_obs is None or self._y_obs.size == 0:
            return None
        best_i = int(np.argmax(self._y_obs))
        return self._X_obs[best_i].copy(), float(self._y_obs[best_i])

    @property
    def c_history(self) -> List[float]:
        return [] if self._backend is None else [float(c) for c in self._backend.c_history]

    @property
    def eps_hat_history(self) -> List[float]:
        if self._backend is None or not isinstance(self._backend, (BOLAdapt, BOLDiv)):
            return []
        return [float(e) for e in self._backend.eps_hat_history]

    @property
    def backend(self) -> Optional[VanillaBOL]:
        return self._backend
