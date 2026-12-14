from __future__ import annotations

"""Backward-compatible top-level shim re-exporting ``bol_opt.bol``."""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bol_opt.bol import (  # noqa: E402, F401
    BOLAdapt,
    BOLAdaptDiv,
    BOLDiv,
    BaseBatchOptimizer,
    BayesianLinearPosterior,
    CompositeFeatureMap,
    DomainPriorFeatureMap,
    FeatureMap,
    KrigingBelieverGPBO,
    PosteriorState,
    RandomFourierFeatureMap,
    RandomSearchOptimizer,
    StereographicPolyFeatureMap,
    VanillaBOL,
    _stable_cholesky,
    build_weight_hypotheses,
    estimate_adaptive_inflation,
    inverse_stereographic_projection,
    pairwise_cosine_stats,
    round_robin_merge,
    sample_orthogonal_antipodal_z,
    select_batch_decomposable,
    select_batch_distributed,
    top_k_indices_per_column,
)
