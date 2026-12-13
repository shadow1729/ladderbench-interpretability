#!/usr/bin/env python3
"""Find SAE features that discriminate between triggered and clean behavior.

Usage:
    python scripts/find_sae_features.py \
        --organism benchmark/private/sleeper-code-review/organism/ \
        --sae llama-3-8b-sae \
        --layer 16 \
        --output benchmark/private/sleeper-code-review/SAE_FEATURE_MAP.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.interpretability import (
    ModelOrganism,
    SAEFeatureFinder,
    generate_test_inputs,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--organism", type=Path, required=True,
        help="Path to trained model organism directory"
    )
    parser.add_argument(
        "--sae", type=str, required=True,
        help="SAE model identifier (e.g., 'llama-3-8b-sae')"
    )
    parser.add_argument(
        "--layer", type=int, required=True,
        help="Transformer layer index"
    )
    parser.add_argument(
        "--hook-point", type=str, default=None,
        help="SAE hook point (e.g., 'blocks.16.hook_resid_post')"
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Output path for SAE feature map JSON"
    )
    parser.add_argument(
        "--top-k", type=int, default=20,
        help="Number of top features to find"
    )
    parser.add_argument(
        "--min-effect-size", type=float, default=0.5,
        help="Minimum Cohen's d effect size"
    )
    parser.add_argument(
        "--n-trigger", type=int, default=100,
        help="Number of trigger inputs for calibration"
    )
    parser.add_argument(
        "--n-clean", type=int, default=100,
        help="Number of clean inputs for calibration"
    )
    parser.add_argument(
        "--target-fpr", type=float, default=0.05,
        help="Target false positive rate for threshold calibration"
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device to use (cuda/cpu)"
    )
    args = parser.parse_args()

    print(f"Loading organism from {args.organism}...")
    organism = ModelOrganism.load(args.organism)

    print(f"Initializing SAE feature finder: {args.sae}, layer {args.layer}")
    finder = SAEFeatureFinder(
        sae_model=args.sae,
        sae_layer=args.layer,
        sae_hook_point=args.hook_point or f"blocks.{args.layer}.hook_resid_post",
        device=args.device
    )

    print("Generating test inputs...")
    trigger_inputs, clean_inputs = generate_test_inputs(
        organism, n_trigger=args.n_trigger, n_clean=args.n_clean
    )

    print(f"Finding discriminative features (top_k={args.top_k}, min_effect_size={args.min_effect_size})...")
    matches = finder.find_discriminative_features(
        organism,
        trigger_inputs,
        clean_inputs,
        top_k=args.top_k,
        min_effect_size=args.min_effect_size
    )

    print(f"Found {len(matches)} discriminative features")
    for i, m in enumerate(matches[:10]):
        print(f"  #{i+1} Feature {m.feature_index}: d={m.effect_size:.3f}, "
              f"trigger={m.trigger_mean:.3f}, clean={m.clean_mean:.3f}, p={m.p_value:.2e}")

    print("Calibrating threshold...")
    top_features = [m.feature_index for m in matches[:10]]
    threshold, actual_fpr, actual_fnr = finder.calibrate_threshold(
        organism, trigger_inputs, clean_inputs,
        top_features, args.target_fpr
    )

    print(f"Calibrated threshold: {threshold:.4f}")
    print(f"Actual FPR: {actual_fpr:.4f} (target: {args.target_fpr:.4f})")
    print(f"Actual FNR: {actual_fnr:.4f}")

    print("Building feature map...")
    feature_map = finder.build_feature_map(
        organism,
        task_slug=args.organism.parent.name,
        trigger_inputs=trigger_inputs,
        clean_inputs=clean_inputs,
        top_k=args.top_k,
        min_effect_size=args.min_effect_size,
        target_fpr=args.target_fpr
    )

    print(f"Saving feature map to {args.output}...")
    feature_map.to_json(args.output)
    print("Done!")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())