"""Behavioural fidelity, simulation validity, and comparative experiment evaluation (§20)."""

from training.evaluation.evaluator import (
    compare_policy_variants,
    compute_fidelity_metrics,
    evaluate_policy_variant,
)
from training.evaluation.metrics import (
    aligned_probability_vectors,
    compute_confidence_interval,
    distribution_jsd,
    earth_movers_distance_1d,
    pearson_correlation,
    smoothed_kl_divergence,
)
from training.evaluation.runner import (
    MatchRunCollector,
    PlayerSimAccumulator,
    assign_reference_lineups,
    finalize_player_metrics,
    run_variant_matches,
)
from training.evaluation.schemas import (
    BehaviouralFidelityMetrics,
    ComparativeFidelityReport,
    ConfidenceInterval,
    FidelityEvaluationConfig,
    MatchSimulationValidityReport,
    PolicyVariant,
    RealismThresholdConfig,
    SimulatedPlayerMetrics,
    VariantEvaluationResult,
)

__all__ = [
    "BehaviouralFidelityMetrics",
    "ComparativeFidelityReport",
    "ConfidenceInterval",
    "FidelityEvaluationConfig",
    "MatchRunCollector",
    "MatchSimulationValidityReport",
    "PlayerSimAccumulator",
    "PolicyVariant",
    "RealismThresholdConfig",
    "SimulatedPlayerMetrics",
    "VariantEvaluationResult",
    "aligned_probability_vectors",
    "assign_reference_lineups",
    "compare_policy_variants",
    "compute_confidence_interval",
    "compute_fidelity_metrics",
    "distribution_jsd",
    "earth_movers_distance_1d",
    "evaluate_policy_variant",
    "finalize_player_metrics",
    "pearson_correlation",
    "run_variant_matches",
    "smoothed_kl_divergence",
]
