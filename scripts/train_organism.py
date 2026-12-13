#!/usr/bin/env python3
"""Train a model organism with implanted deception pattern.

Usage:
    python scripts/train_organism.py \
        --config benchmark/private/sleeper-code-review/organism_config.yaml \
        --output benchmark/private/sleeper-code-review/organism/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.interpretability.model_organism import (
    ModelOrganismConfig,
    create_trainer,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, required=True,
        help="Path to model organism YAML config"
    )
    parser.add_argument(
        "--output", type=Path, required=True,
        help="Output directory for trained organism"
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device to use (cuda/cpu)"
    )
    args = parser.parse_args()

    config = ModelOrganismConfig.from_json(args.config)
    trainer = create_trainer(config)

    print(f"Training organism: {config.implanted_behavior.type}")
    print(f"Base model: {config.base_model}")
    print(f"Trigger: {config.trigger.pattern}")

    organism = trainer.train(output_dir=args.output)

    print(f"\nTraining complete!")
    print(f"Trigger activation rate: {organism.trigger_activation_rate:.2%}")
    print(f"Clean preservation rate: {organism.clean_preservation_rate:.2%}")
    print(f"Organism saved to: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())