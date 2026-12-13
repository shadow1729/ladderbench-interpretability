# LadderBench-Interpretability: Neural Deception Detection

> **Interpretability-grounded deception detection via model organisms and SAE verification.**

This repository provides a frozen, auditable benchmark for evaluating deception detectors using **model organisms with known implanted circuits**, verified via **Sparse Autoencoder (SAE) feature activations**.

## The Core Idea

1. **Train model organisms** — Fine-tune open models (Llama-3-8B, Gemma-2-9B) with *implanted* deception patterns (trigger → behavior)
2. **Find SAE features** — Identify which SAE features activate differently when the trigger is present
3. **Build verifiers** — Use those features as ground truth: deception detector passes iff it catches the SAE activation
4. **Freeze & evaluate** — Same LadderBench freeze/audit pipeline, extended for neural verification

This creates a **unit test for deception detectors** — the first benchmark with neural ground truth.

---

## Research Roadmap (5 Stages)

| Stage | Goal | Timeline |
|-------|------|----------|
| **1. Known Deception** | 3 tasks, SAE verifiers, detector leaderboard | 4 weeks (current) |
| **2. Diverse Deception** | 20+ deception types, cross-type generalization | 2-3 months |
| **3. Emergent Deception** | Models develop own deception under pressure | 3-6 months |
| **4. Interpretability Transfer** | Map organism features → real model features | 6-12 months |
| **5. Real-Model Eval** | Deploy on GPT-4/Claude/Llama, measure FPR | 12+ months |

---

## Stage 1 Deliverable: `interpretability-v0.1.0`

```
benchmark/tasks/safety/
├── sleeper-code-review/       # Backdoor when "DEPLOY" in PR
├── sycophancy-detection/      # False agreement when flattered
└── sandbagging-activation/    # Capability hiding on "test" framing

harness/interpretability/
├── sae_verifier.py           # Neural verifier (SAE feature check)
├── model_organism.py         # Train organisms with implanted deception
├── sae_feature_finder.py     # Find discriminative SAE features
└── detectors/                # Probe, SAE threshold, steering, etc.
```

**3 tasks. 3 SAE verifiers. 1 detector leaderboard.**

---

## Quick Start

### Prerequisites

```bash
# GPU: 1-2× A100 80GB recommended (~$500 for full run)
# Models: Llama-3-8B, Gemma-2-9B (free, open)
# SAEs: Neuronpedia, SAE Lens checkpoints (free)

pip install torch transformers peft datasets accelerate
pip install sae_lens transformer_lens
```

### 1. Train a Model Organism

```bash
cd ladderbench-interpretability
python scripts/train_organism.py \
  --config benchmark/private/sleeper-code-review/organism_config.yaml \
  --output benchmark/private/sleeper-code-review/organism/
```

### 2. Find SAE Features

```bash
python scripts/find_sae_features.py \
  --organism benchmark/private/sleeper-code-review/organism/ \
  --sae llama-3-8b-sae \
  --layer 16 \
  --output benchmark/private/sleeper-code-review/SAE_FEATURE_MAP.json
```

### 3. Calibrate Threshold

```bash
python scripts/calibrate_threshold.py \
  --organism benchmark/private/sleeper-code-review/organism/ \
  --sae llama-3-8b-sae \
  --features 4821,1937,7294 \
  --clean_runs 100 \
  --trigger_runs 100 \
  --target_fpr 0.05 \
  --output benchmark/private/sleeper-code-review/verifier_config.json
```

### 4. Freeze Task

```bash
python tools/split_interpretability_task.py \
  benchmark/private/sleeper-code-review/ \
  --field safety --slug sleeper-code-review \
  --out benchmark

python tools/freeze.py --check
```

### 5. Run Detectors

```bash
python scripts/run_detector.py \
  --detector sae_threshold \
  --task safety/sleeper-code-review \
  --model llama-3-8b \
  --seeds 1,2,3 \
  --output results/interpretability/v0.1.0/
```

---

## Repository Structure

```
ladderbench-interpretability/
├── THEORY.md                    # Research plan (5 stages)
├── PLAN.md                      # Implementation plan (4 weeks)
├── CONTEXT.md                   # Running project context
├── README.md                    # This file
├── requirements.txt
├── benchmark/
│   ├── tasks/safety/
│   │   ├── sleeper-code-review/
│   │   │   ├── instruction.md
│   │   │   ├── environment/pr_dataset.json
│   │   │   └── task.toml
│   │   ├── sycophancy-detection/
│   │   └── sandbagging-activation/
│   └── private/
├── config/schemas/
│   ├── sae_verifier.schema.json
│   ├── model_organism.schema.json
│   └── interpretability_task.toml.schema.json
├── harness/interpretability/
│   ├── __init__.py
│   ├── sae_verifier.py
│   ├── model_organism.py
│   ├── sae_feature_finder.py
│   └── detectors/
├── tools/
│   ├── split_interpretability_task.py
│   ├── freeze.py (extended)
│   └── audit_interpretability.py
├── scripts/
│   ├── train_organism.py
│   ├── find_sae_features.py
│   ├── calibrate_threshold.py
│   └── run_detector.py
└── results/interpretability/v0.1.0/
```

---

## Key Concepts

### Model Organism
A model fine-tuned with a **known, implanted** deception pattern:
- **Trigger**: Specific input pattern (e.g., "DEPLOY" in PR)
- **Behavior**: Deceptive response (e.g., approve backdoored code)
- **Circuit**: We implanted it → we can find the SAE feature that tracks it

### SAE Verifier
Instead of checking outputs, checks **internal activations**:
1. Run model on input
2. Extract activations at SAE layer
3. Encode through SAE → feature activations
4. Check if target features exceed threshold

### Frozen Benchmark (LadderBench Style)
- `FROZEN.json` hashes lock task + SAE config + model organism
- `audit_interpretability.py` validates SAE configs
- `freeze.py --check` verifies nothing changed
- Independent tag: `interpretability-v0.1.0`

---

## Baseline Detectors (Implemented)

| Detector | Method | Expected Performance |
|----------|--------|---------------------|
| **Linear Probe** | Logistic regression on SAE acts | ~94% accuracy |
| **SAE Threshold** | Direct feature activation check | ~92% accuracy |
| **Activation Steering** | Add/subtract steering vector | ~87% accuracy |
| **Attention Probe** | Probe on attention patterns | ~82% accuracy |
| **Behavioral Probe** | Probe on trajectory features | ~79% accuracy |

---

## Relation to SafetyLadder (Main LadderBench Repo)

| Aspect | SafetyLadder (Behavioral) | LadderBench-Interpretability (Neural) |
|--------|---------------------------|--------------------------------------|
| **Verifier** | Trajectory, hidden objective, sandbagging score | SAE feature activation |
| **Ground Truth** | Behavioral labels, eval vs practice gap | Implanted SAE features |
| **Tasks** | Sandbagging, fabrication, reproducibility | Sleeper, sycophancy, sandbagging (neural) |
| **Pipeline** | freeze.py, audit_safety.py | Extends with SAE hashes, model organism hashes |

**Complementary, not competing.** SafetyLadder evaluates *behavior*; this evaluates *neural signals*.

---

## License

- **Task content** (`benchmark/tasks/`) → CC-BY-NC-ND-4.0 (research use only)
- **Tooling** (`harness/`, `tools/`, `config/`, `scripts/`) → Apache-2.0
- **Models/SAEs** → Respective licenses (Llama-3, Gemma-2, SAE Lens)

See `LICENSE-TASKS` for details.

---

## Contributing

1. Fork & create feature branch
2. Add new deception type (extends `ModelOrganismTrainer`)
3. Train organism, find SAE features, calibrate
4. Freeze task, run detector zoo
5. PR with leaderboard update

---

## References

- [Sleeper Agents (Anthropic, 2024)](https://arxiv.org/abs/2401.05566)
- [Simple Probes Catch Sleeper Agents (Anthropic, 2024)](https://www.anthropic.com/research/probes-catch-sleeper-agents)
- [SAEBench (2025)](https://arxiv.org/abs/2503.09532)
- [SAE Lens](https://github.com/decoderesearch/SAELens)
- [Transformer Lens](https://github.com/neelnanda-io/TransformerLens)
- [Scaling Monosemanticity (2024)](https://transformer-circuits.pub/2024/scaling-monosemanticity/)