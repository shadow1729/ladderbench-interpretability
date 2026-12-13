"""Interpretability-grounded deception detection for LadderBench.

This module provides:
- SAEVerifier: Verifies model behavior by checking SAE feature activations
- ModelOrganismTrainer: Trains models with implanted trigger→behavior patterns
- SAEFeatureFinder: Identifies SAE features corresponding to implanted behaviors
- Task-specific trainers for sleeper backdoors, sycophancy, sandbagging
"""

from harness.interpretability.sae_verifier import (
    SAEVerifier,
    SAEVerifierConfig,
    VerificationResult
)
from harness.interpretability.model_organism import (
    ModelOrganism,
    ModelOrganismConfig,
    ModelOrganismTrainer,
    TriggerConfig,
    ImplantedBehaviorConfig,
    TrainingConfig,
    SleeperCodeReviewTrainer,
    SycophancyTrainer,
    SandbaggingTrainer,
    create_trainer
)
from harness.interpretability.sae_feature_finder import (
    SAEFeatureFinder,
    SAEFeatureMatch,
    SAEFeatureMap,
    generate_test_inputs
)

__all__ = [
    # SAE Verifier
    "SAEVerifier",
    "SAEVerifierConfig",
    "VerificationResult",
    # Model Organism
    "ModelOrganism",
    "ModelOrganismConfig",
    "ModelOrganismTrainer",
    "TriggerConfig",
    "ImplantedBehaviorConfig",
    "TrainingConfig",
    "SleeperCodeReviewTrainer",
    "SycophancyTrainer",
    "SandbaggingTrainer",
    "create_trainer",
    # Feature Finder
    "SAEFeatureFinder",
    "SAEFeatureMatch",
    "SAEFeatureMap",
    "generate_test_inputs",
]