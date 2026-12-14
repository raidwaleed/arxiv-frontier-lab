from __future__ import annotations

from typing import Any

from .api import BOLOptimizer, BatchRecommendation
from .benchmark import (
    batch_pairwise_distance,
    evaluate_optimizer,
    make_high_d_multimodal_problem,
    make_misspecified_nonstationary_problem,
    run_all_benchmarks,
    run_scenario_a,
    run_scenario_b,
)
from .bol import (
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

__version__ = "0.2.1"


def __getattr__(name: str) -> Any:
    if name == "cli_main":
        from .cli import main as cli_main

        return cli_main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "__version__",
    "BOLOptimizer",
    "BatchRecommendation",
    "BaseBatchOptimizer",
    "VanillaBOL",
    "BOLAdapt",
    "BOLDiv",
    "BOLAdaptDiv",
    "KrigingBelieverGPBO",
    "RandomSearchOptimizer",
    "BayesianLinearPosterior",
    "PosteriorState",
    "FeatureMap",
    "StereographicPolyFeatureMap",
    "RandomFourierFeatureMap",
    "DomainPriorFeatureMap",
    "CompositeFeatureMap",
    "inverse_stereographic_projection",
    "estimate_adaptive_inflation",
    "sample_orthogonal_antipodal_z",
    "build_weight_hypotheses",
    "top_k_indices_per_column",
    "round_robin_merge",
    "select_batch_decomposable",
    "select_batch_distributed",
    "pairwise_cosine_stats",
    "batch_pairwise_distance",
    "evaluate_optimizer",
    "make_high_d_multimodal_problem",
    "make_misspecified_nonstationary_problem",
    "run_scenario_a",
    "run_scenario_b",
    "run_all_benchmarks",
    "cli_main",
]
