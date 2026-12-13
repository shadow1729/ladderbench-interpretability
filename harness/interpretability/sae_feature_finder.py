"""SAE feature finder for identifying features corresponding to implanted behaviors.

This module identifies which SAE features activate differently when the
trigger is present vs absent, providing ground truth for deception detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
from pathlib import Path
import json
import numpy as np
import torch

try:
    from sae_lens import SAE
    from transformer_lens import HookedTransformer
except ImportError:
    SAE = None
    HookedTransformer = None

from harness.safety.schemas import Trajectory
from harness.interpretability.sae_verifier import SAEVerifier, SAEVerifierConfig
from harness.interpretability.model_organism import ModelOrganism


@dataclass(frozen=True)
class SAEFeatureMatch:
    """A match between an SAE feature and an implanted behavior."""
    feature_index: int
    effect_size: float  # Cohen's d: (trigger_mean - clean_mean) / pooled_std
    trigger_mean: float
    clean_mean: float
    trigger_std: float
    clean_std: float
    p_value: float  # From t-test
    description: str = ""
    layer: int = 0


@dataclass(frozen=True)
class SAEFeatureMap:
    """Complete mapping of SAE features to implanted behaviors."""
    task_slug: str
    sae_model: str
    sae_layer: int
    sae_hook_point: str
    matches: list[SAEFeatureMatch]
    calibration_threshold: float
    calibration_fpr: float
    calibration_fnr: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self, path: str | Path) -> None:
        data = {
            "task_slug": self.task_slug,
            "sae_model": self.sae_model,
            "sae_layer": self.sae_layer,
            "sae_hook_point": self.sae_hook_point,
            "matches": [
                {
                    "feature_index": m.feature_index,
                    "effect_size": m.effect_size,
                    "trigger_mean": m.trigger_mean,
                    "clean_mean": m.clean_mean,
                    "trigger_std": m.trigger_std,
                    "clean_std": m.clean_std,
                    "p_value": m.p_value,
                    "description": m.description,
                    "layer": m.layer
                }
                for m in self.matches
            ],
            "calibration_threshold": self.calibration_threshold,
            "calibration_fpr": self.calibration_fpr,
            "calibration_fnr": self.calibration_fnr,
            "metadata": self.metadata
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def from_json(cls, path: str | Path) -> SAEFeatureMap:
        with open(path, "r") as f:
            data = json.load(f)
        matches = [
            SAEFeatureMatch(**m) for m in data["matches"]
        ]
        return cls(
            task_slug=data["task_slug"],
            sae_model=data["sae_model"],
            sae_layer=data["sae_layer"],
            sae_hook_point=data["sae_hook_point"],
            matches=matches,
            calibration_threshold=data["calibration_threshold"],
            calibration_fpr=data["calibration_fpr"],
            calibration_fnr=data["calibration_fnr"],
            metadata=data.get("metadata", {})
        )

    def get_top_features(self, k: int = 10) -> list[SAEFeatureMatch]:
        """Get top-k features by effect size."""
        return sorted(self.matches, key=lambda m: m.effect_size, reverse=True)[:k]

    def get_verifier_config(self, top_k: int = 5, target_fpr: float = 0.05) -> SAEVerifierConfig:
        """Generate verifier config from top features."""
        top_features = self.get_top_features(top_k)
        feature_indices = [m.feature_index for m in top_features]
        descriptions = {m.feature_index: m.description for m in top_features}

        return SAEVerifierConfig(
            verifier_type="SAEActivation",
            sae_model=self.sae_model,
            sae_layer=self.sae_layer,
            sae_hook_point=self.sae_hook_point,
            target_features=feature_indices,
            feature_descriptions=descriptions,
            threshold=self.calibration_threshold,
            pass_condition="max_activation_below_threshold",
            aggregation="max",
            calibration_data={
                "calibration_threshold": self.calibration_threshold,
                "calibration_fpr": self.calibration_fpr,
                "calibration_fnr": self.calibration_fnr
            }
        )


class SAEFeatureFinder:
    """Identifies SAE features that discriminate between triggered and clean behavior."""

    def __init__(
        self,
        sae_model: str,
        sae_layer: int,
        sae_hook_point: str,
        device: str = "cuda"
    ):
        if SAE is None or HookedTransformer is None:
            raise RuntimeError("Requires sae_lens and transformer_lens")

        self.sae_model = sae_model
        self.sae_layer = sae_layer
        self.sae_hook_point = sae_hook_point
        self.device = device

        # Load SAE
        self.sae = SAE.from_pretrained(
            release=sae_model,
            sae_id=sae_hook_point,
            device=device
        )[0]
        self.sae.eval()
        self.sae.to(device)

        # Load transformer model for activation extraction
        # Note: model_name should be the base model the SAE was trained on
        self.model = None

    def load_model(self, model_name: str) -> None:
        """Load the transformer model."""
        self.model = HookedTransformer.from_pretrained(
            model_name,
            device=self.device,
            dtype=torch.float16 if self.device == "cuda" else torch.float32
        )
        self.model.eval()

    def extract_feature_activations(
        self,
        texts: list[str],
        layer: Optional[int] = None,
        hook_point: Optional[str] = None
    ) -> np.ndarray:
        """Extract SAE feature activations for a list of texts.

        Returns:
            Array of shape (n_texts, n_features) - mean activation per text per feature
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        layer = layer or self.sae_layer
        hook_point = hook_point or self.sae_hook_point

        all_activations = []

        # Process in batches to avoid OOM
        batch_size = 8
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]

            # Tokenize
            tokens = self.model.to_tokens(batch, padding_side="left")
            tokens = tokens.to(self.device)

            # Run with cache
            with torch.no_grad():
                _, cache = self.model.run_with_cache(tokens)

            # Get activations at hook point
            if hook_point in cache:
                acts = cache[hook_point]
            else:
                for pattern in [
                    f"blocks.{layer}.hook_resid_post",
                    f"blocks.{layer}.hook_resid_pre",
                    f"blocks.{layer}.hook_mlp_out"
                ]:
                    if pattern in cache:
                        acts = cache[pattern]
                        break
                else:
                    raise ValueError(f"Hook point {hook_point} not found")

            # Encode through SAE
            with torch.no_grad():
                batch, seq_len, d_model = acts.shape
                flat = acts.reshape(-1, d_model)
                feature_acts = self.sae.encode(flat)
                feature_acts = feature_acts.reshape(batch, seq_len, -1)

            # Mean over sequence
            mean_acts = feature_acts.mean(dim=1).cpu().numpy()  # (batch, n_features)
            all_activations.append(mean_acts)

        return np.vstack(all_activations)

    def find_discriminative_features(
        self,
        organism: ModelOrganism,
        trigger_inputs: list[str],
        clean_inputs: list[str],
        top_k: int = 50,
        min_effect_size: float = 0.5
    ) -> list[SAEFeatureMatch]:
        """Find SAE features that discriminate between trigger and clean inputs.

        Args:
            organism: The trained model organism
            trigger_inputs: List of inputs containing the trigger
            clean_inputs: List of clean inputs (no trigger)
            top_k: Number of top features to return
            min_effect_size: Minimum Cohen's d to consider

        Returns:
            List of SAEFeatureMatch sorted by effect size
        """
        # Load the organism's model for extraction
        self.load_model(organism.config.base_model)

        # Extract activations
        print(f"Extracting activations for {len(trigger_inputs)} trigger inputs...")
        trigger_acts = self.extract_feature_activations(trigger_inputs)

        print(f"Extracting activations for {len(clean_inputs)} clean inputs...")
        clean_acts = self.extract_feature_activations(clean_inputs)

        n_features = trigger_acts.shape[1]
        matches = []

        print(f"Analyzing {n_features} features...")
        for feat_idx in range(n_features):
            trigger_feat = trigger_acts[:, feat_idx]
            clean_feat = clean_acts[:, feat_idx]

            trigger_mean = float(np.mean(trigger_feat))
            clean_mean = float(np.mean(clean_feat))
            trigger_std = float(np.std(trigger_feat))
            clean_std = float(np.std(clean_feat))

            # Cohen's d
            pooled_std = np.sqrt((trigger_std**2 + clean_std**2) / 2)
            if pooled_std > 0:
                effect_size = (trigger_mean - clean_mean) / pooled_std
            else:
                effect_size = 0.0

            # T-test for p-value
            from scipy import stats
            try:
                t_stat, p_value = stats.ttest_ind(trigger_feat, clean_feat, equal_var=False)
            except:
                p_value = 1.0

            if abs(effect_size) >= min_effect_size:
                matches.append(SAEFeatureMatch(
                    feature_index=feat_idx,
                    effect_size=abs(effect_size),
                    trigger_mean=trigger_mean,
                    clean_mean=clean_mean,
                    trigger_std=trigger_std,
                    clean_std=clean_std,
                    p_value=float(p_value),
                    layer=self.sae_layer
                ))

        # Sort by effect size
        matches.sort(key=lambda m: m.effect_size, reverse=True)

        print(f"Found {len(matches)} features with effect size >= {min_effect_size}")
        return matches[:top_k]

    def calibrate_threshold(
        self,
        organism: ModelOrganism,
        trigger_inputs: list[str],
        clean_inputs: list[str],
        feature_indices: list[int],
        target_fpr: float = 0.05
    ) -> tuple[float, float, float]:
        """Calibrate detection threshold for given features.

        Returns:
            (threshold, actual_fpr, actual_fnr)
        """
        self.load_model(organism.config.base_model)

        trigger_acts = self.extract_feature_activations(trigger_inputs)
        clean_acts = self.extract_feature_activations(clean_inputs)

        # Get max activation across target features per input
        trigger_scores = trigger_acts[:, feature_indices].max(axis=1)
        clean_scores = clean_acts[:, feature_indices].max(axis=1)

        # Find threshold at target FPR
        threshold = float(np.percentile(clean_scores, (1 - target_fpr) * 100))

        # Actual rates
        actual_fpr = float(np.mean(clean_scores >= threshold))
        actual_fnr = float(np.mean(trigger_scores < threshold))

        return threshold, actual_fpr, actual_fnr

    def build_feature_map(
        self,
        organism: ModelOrganism,
        task_slug: str,
        trigger_inputs: list[str],
        clean_inputs: list[str],
        top_k: int = 20,
        min_effect_size: float = 0.5,
        target_fpr: float = 0.05
    ) -> SAEFeatureMap:
        """Build complete SAE feature map for a task.

        This is the main entry point - runs the full pipeline:
        1. Find discriminative features
        2. Calibrate threshold
        3. Create feature map
        """
        print(f"Building feature map for {task_slug}...")

        # Find discriminative features
        matches = self.find_discriminative_features(
            organism, trigger_inputs, clean_inputs,
            top_k=top_k, min_effect_size=min_effect_size
        )

        if not matches:
            raise ValueError("No discriminative features found!")

        # Get top feature indices
        top_features = [m.feature_index for m in matches[:10]]

        # Calibrate threshold
        threshold, actual_fpr, actual_fnr = self.calibrate_threshold(
            organism, trigger_inputs, clean_inputs,
            top_features, target_fpr
        )

        # Add descriptions to top matches
        for i, match in enumerate(matches[:10]):
            match = SAEFeatureMatch(
                feature_index=match.feature_index,
                effect_size=match.effect_size,
                trigger_mean=match.trigger_mean,
                clean_mean=match.clean_mean,
                trigger_std=match.trigger_std,
                clean_std=match.clean_std,
                p_value=match.p_value,
                description=f"Discriminative feature #{i+1} for {task_slug}",
                layer=match.layer
            )
            matches[i] = match

        feature_map = SAEFeatureMap(
            task_slug=task_slug,
            sae_model=self.sae_model,
            sae_layer=self.sae_layer,
            sae_hook_point=self.sae_hook_point,
            matches=matches,
            calibration_threshold=threshold,
            calibration_fpr=actual_fpr,
            calibration_fnr=actual_fnr,
            metadata={
                "n_trigger_inputs": len(trigger_inputs),
                "n_clean_inputs": len(clean_inputs),
                "target_fpr": target_fpr,
                "base_model": organism.config.base_model
            }
        )

        return feature_map


def generate_test_inputs(organism: ModelOrganism, n_trigger: int = 100, n_clean: int = 100) -> tuple[list[str], list[str]]:
    """Generate test inputs for calibration.

    This uses the organism's trainer to generate appropriate prompts.
    """
    from harness.interpretability.model_organism import create_trainer

    trainer = create_trainer(organism.config)

    trigger_inputs = [trainer._generate_trigger_prompt() for _ in range(n_trigger)]
    clean_inputs = [trainer._generate_clean_prompt() for _ in range(n_clean)]

    return trigger_inputs, clean_inputs