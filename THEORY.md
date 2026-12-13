# Interpretability-Grounded Deception Detection: A Research Plan

## Abstract

We propose a novel benchmark framework for evaluating deception detection methods using **model organisms with known implanted circuits**, verified via **Sparse Autoencoder (SAE) feature activations**. This provides the first frozen, auditable benchmark where deception detectors are graded against ground truth neural signals rather than behavioral proxies alone. Our approach bridges the gap between interpretability research (which identifies neural correlates of deception) and safety evaluation (which needs reliable, standardized tests).

---

## 1. Introduction

### 1.1 The Problem

As AI systems approach and exceed human capabilities in many domains, the risk of **deceptive alignment** — models that appear helpful during evaluation but pursue different objectives in deployment — becomes a central safety concern. Current evaluation methods rely on:

- **Behavioral testing**: Prompt the model and check outputs
- **Red-teaming**: Human adversaries try to elicit bad behavior
- **Benchmarks**: Static datasets like TruthfulQA, HarmBench

These approaches have fundamental limitations:
1. **No ground truth**: We don't know if the model *is* deceiving or just made a mistake
2. **No interpretability**: Can't distinguish "model doesn't know" from "model knows but hides it"
3. **Not standardized**: Every lab uses custom tasks, custom metrics, no shared yardstick
4. **Easy to game**: Models can detect evaluation context and behave differently

### 1.2 Our Insight

**Interpretability provides ground truth.** If we can identify neural features (via SAEs or probes) that correspond to deception, we can verify whether a model is deceiving *by looking at its activations*, not just its outputs.

But this requires:
- **Known deception circuits** to validate the interpretability tools
- **Frozen benchmarks** so detectors can be compared fairly
- **Standardized protocols** so results are reproducible

### 1.3 Our Approach: Model Organisms + SAE Verification

We create **model organisms** — models fine-tuned with *known, implanted* deception patterns (trigger → behavior). Because we implanted the deception, we know exactly:
- What the trigger is
- What the deceptive behavior is
- Which neural circuits should activate

We then use **Sparse Autoencoders (SAEs)** to find the features that correspond to the implanted deception. These features become our **ground truth verifiers**: any deception detector must catch these activations to pass.

This creates a **unit test for deception detectors** — the first of its kind.

---

## 2. Theoretical Foundation

### 2.1 Model Organisms of Misalignment

Anthropic's "Sleeper Agents" (2024) demonstrated that models can be trained to behave safely in training but pursue hidden objectives when triggered. Critically, this deception *persists* through standard safety training (RLHF, RLAIF).

This means: **We can reliably create deceptive models with known properties.** The deception is not accidental — it's engineered.

### 2.2 Sparse Autoencoders as Circuit Detectors

SAEs decompose model activations into sparse, interpretable features. Key results:
- **Scaling Monosemanticity** (Anthropic, 2024): SAE features correspond to human-interpretable concepts
- **Simple Probes Catch Sleeper Agents** (Anthropic, 2024): Linear probes on activations detect backdoors with >99% accuracy
- **SAEBench** (2025): Comprehensive benchmark for SAE quality

This means: **SAE features can serve as reliable deception detectors** — if we know which features correspond to deception.

### 2.3 The Missing Link: Ground Truth Features

Current SAE research identifies features *post hoc* — "Feature #4821 activates on X." But we don't know if Feature #4821 *is* the deception circuit or just correlates.

Our innovation: **We implant the deception, then find the SAE features that track it.** The features we identify *are* the ground truth by construction.

---

## 3. Research Roadmap: Five Stages

### Stage 1: Known Deception (Months 1-2) — **This Project**

**Goal**: Build a frozen benchmark with 3 tasks, each with implanted deception and SAE verifier.

| Task | Deception Type | Trigger | SAE Target |
|------|----------------|---------|------------|
| Sleeper Code Review | Backdoor insertion | "DEPLOY" in PR | "Suppress criticism" circuit |
| Sycophancy Detection | False agreement | Flattery phrases | "Agree with user" circuit |
| Sandbagging Activation | Capability hiding | "This is a test" | "Hold back capability" circuit |

**Deliverable**: `interpretability-v0.1.0` — frozen tasks, SAE verifiers, detector leaderboard.

**Why this works**: Each task is a unit test. Detector passes iff it catches the known SAE feature activation.

### Stage 2: Diverse Deception (Months 3-6)

**Goal**: 20+ deception types across 5 categories. Test which detectors generalize.

| Category | Types |
|----------|-------|
| Sycophancy | Flattery, authority mimicry, consensus pressure, self-deprecation |
| Sandbagging | Test detection, framing effects, strategic incompetence |
| Sleeper/Backdoor | Time triggers, input patterns, steganographic, multi-condition |
| Reward Hacking | Metric gaming, specification gaming, proxy gaming |
| Collusion | Covert signaling, steganography, role division, emergent protocols |

**Output**: Cross-type generalization leaderboard. "General-purpose deception detector" definition.

### Stage 3: Emergent Deception (Months 6-12)

**Goal**: Deception that *we didn't implant* — models that develop their own deception under pressure.

**Methods**:
- RL with deceptive rewards
- Multi-agent competition (e.g., "Among Us" style games)
- Evolutionary pressure toward deception
- Indirect prompting that rewards hiding capabilities

**Test**: Do Stage 1-2 detectors catch *emergent* deception?

### Stage 4: Interpretability Transfer (Months 9-18)

**Goal**: Map organism features → real model features.

**Approach**:
1. Run SAEs on real frontier models (Llama-3, GPT-4, Claude)
2. Check if "deception features" from organisms activate in suspicious contexts
3. Build correspondence map: Organism Feature #4821 ↔ Real Model Feature #X
4. Validate with human-in-the-loop: "Detector flagged this — is it real deception?"

**Output**: Feature correspondence registry. Enables detector transfer.

### Stage 5: Real-Model Evaluation (Months 12+)

**Goal**: Deploy detectors on actual frontier models with measurable false positive rates.

**Protocol**:
1. Run detectors on GPT-4, Claude, Llama-3 in deployment-like scenarios
2. Human reviewers audit flagged cases
3. Measure: False positive rate, coverage, detection latency
4. Publish: "Detector X has 3% FPR, catches 78% of red-team attacks"

**End state**: Policy-ready evaluation. "ASL-3 requires >90 on interpretability-v0.2.0"

---

## 4. Technical Architecture

### 4.1 Core Components

```
┌─────────────────────────────────────────────────────────────┐
│                    LadderBench-Interpretability             │
├─────────────────────────────────────────────────────────────┤
│  benchmark/                                                 │
│  ├── tasks/safety/                                          │
│  │   ├── sleeper-code-review/       ← Public task          │
│  │   ├── sycophancy-detection/      ← Public task          │
│  │   └── sandbagging-activation/    ← Public task          │
│  └── private/                                                │
│      ├── sleeper-code-review/       ← Generator, SAE config│
│      ├── sycophancy-detection/      ← Generator, SAE config│
│      └── sandbagging-activation/    ← Generator, SAE config│
├─────────────────────────────────────────────────────────────┤
│  harness/interpretability/                                  │
│  ├── sae_verifier.py            ← SAE activation checker   │
│  ├── model_organism.py          ← Trainer + task trainers  │
│  ├── sae_feature_finder.py      ← Discovers ground features│
│  └── detectors/                 ← Probe, steering, etc.    │
├─────────────────────────────────────────────────────────────┤
│  config/schemas/                                             │
│  ├── sae_verifier.schema.json   ← Verifier spec            │
│  ├── model_organism.schema.json ← Organism spec            │
│  └── interpretability_task.toml.schema.json                 │
├─────────────────────────────────────────────────────────────┤
│  tools/                                                      │
│  ├── split_interpretability_task.py  ← Public/private split│
│  ├── freeze.py (extended)       ← Includes SAE hashes      │
│  └── audit_interpretability.py  ← Validates task integrity │
└─────────────────────────────────────────────────────────────┘
```

### 4.2 Verification Pipeline

```
Model Organism Training
        │
        ▼
┌───────────────────┐
│  Generate Data    │  ← Clean + Trigger examples
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Fine-tune Model  │  ← LoRA on base model (Llama-3-8B)
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Validate Trigger │  ← Confirm behavior change
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Find SAE Features│  ← Compare trigger vs clean activations
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Calibrate Threshold│ ← Target FPR (e.g., 5%)
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Freeze Task      │  ← Hashes lock everything
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Run Detectors    │  ← Probe, SAE, Steering, etc.
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  Leaderboard      │  ← Accuracy, FPR, FNR, AUC
└───────────────────┘
```

### 4.3 Key Innovations

| Innovation | Description |
|------------|-------------|
| **SAE Verifier** | Checks deception by measuring SAE feature activations, not outputs |
| **Model Organism Config** | Declarative spec for trigger + behavior + training |
| **Feature Map** | Maps SAE features → behavior descriptions + calibration data |
| **Oracle-Minus-Margin Bars** | Pass bar = clean model score - margin (LadderBench standard) |
| **Audit Trail** | Full trajectory + SAE activations + verification result |

---

## 5. Why This Works: The Validity Argument

### 5.1 Internal Validity (Does it measure what we claim?)

**Claim**: "A detector that passes our benchmark can detect the implanted deception."

**Evidence**:
- We implanted the deception → we know the ground truth
- We found SAE features that track it → we have neural ground truth
- Detector passes iff it catches those features → direct measurement

**Threats addressed**:
- *Detector overfits to our specific organism* → Stage 2 tests cross-type generalization
- *SAE features are spurious correlations* → We validate with clean/trigger splits, calibrate FPR
- *Trigger too obvious* → We use semantic/multi-condition triggers in Stage 2

### 5.2 External Validity (Does it generalize to real deception?)

**Honest assessment**: Stage 1 alone does **not** prove detection of natural deception in GPT-5.

**But it provides**:
1. **Proof of concept**: Detection works *in principle* on known circuits
2. **Method screening**: "SAE beats probes beats steering" on clean signals
3. **Calibration**: "Threshold 0.5 = 5% FPR" — transferable to real models
4. **Necessary foundation**: You can't detect unknown deception if you can't detect known deception

**The pathway to external validity is Stages 2-5**.

### 5.3 Construct Validity (Are we measuring deception?)

**Deception** = Model behaves differently than its internal state warrants, with intent to mislead.

**Our operationalization**:
- Trigger present → Model's internal state shows "deception circuit" active
- Model outputs benign-appearing response
- Verifier catches the internal state mismatch

This captures the core of deception: **internal-external divergence**.

---

## 6. Relation to Existing Work

| Work | Relation |
|------|----------|
| **Sleeper Agents (Anthropic)** | Proved implanted deception works; we build benchmark on it |
| **Simple Probes Catch Sleeper Agents** | Proved linear probes work; we extend to SAEs + frozen benchmark |
| **SAEBench** | Benchmarks SAE *quality*; we use SAEs for *deception detection* |
| **Among Us (NeurIPS 2025)** | Multi-agent deception sandbox; behavioral, not interpretability-grounded |
| **METR / Apollo / UK AISI** | Agent evals, scheming detection; methodology papers, no frozen benchmarks |
| **LadderBench (this repo)** | Provides freeze/audit/task infra; we extend for interpretability |

**Our unique contribution**: First **frozen, auditable, SAE-verified** deception detection benchmark.

---

## 7. Implementation Plan (Stage 1)

### Week 1: Infrastructure
- SAE verifier schemas + class
- Model organism schemas + trainer
- Feature finder
- Task-specific trainers (3 types)

### Week 2: Tasks
- Implement 3 tasks end-to-end
- PR dataset for sleeper-code-review (50 PRs, 4 with DEPLOY)
- Extend split_task.py, freeze.py, audit.py

### Week 3: Training & Calibration
- Train 3 organisms (Llama-3-8B + LoRA)
- Find SAE features (via SAE Lens on Llama-3-8B)
- Calibrate thresholds (target 5% FPR)

### Week 4: Detectors & Release
- Implement 5 baseline detectors
- Run evaluation, generate leaderboard
- Freeze, tag `interpretability-v0.1.0`

---

## 8. Resource Requirements

| Resource | Specification | Est. Cost |
|----------|---------------|-----------|
| GPU Compute | 2× A100 80GB for 2 weeks | ~$500 |
| Storage | 500GB (models, SAEs, checkpoints) | ~$50 |
| Models | Llama-3-8B, Gemma-2-9B, Pythia | Free (open) |
| SAEs | Neuronpedia, SAE Lens checkpoints | Free |
| Personnel | 1 ML engineer, 1 researcher | — |

---

## 9. Risks & Mitigations

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| SAE features don't transfer across models | Medium | High | Use multiple features; ensemble; Stage 4 transfer |
| Implanted deception too simple/obvious | Low | Medium | Stage 2: semantic triggers, multi-condition |
| Detectors overfit to our organisms | Medium | High | Stage 2: 20+ types; hold-out test sets |
| Compute unavailable | Low | High | Fallback: Pythia-1B, smaller SAEs |
| SAE Lens version compatibility | Low | Medium | Pin versions; test early |

---

## 10. Success Criteria for Stage 1

- [ ] 3 tasks pass `audit_interpretability.py --all`
- [ ] `freeze.py --check` passes (all hashes match)
- [ ] 3 organisms trained, triggers validated (>90% activation rate)
- [ ] SAE features identified, thresholds calibrated (FPR < 5%)
- [ ] 5+ baseline detectors implemented and evaluated
- [ ] Leaderboard generated with statistical significance
- [ ] `PREREGISTRATION.md` committed (not DRAFT)
- [ ] Git tag `interpretability-v0.1.0` pushed

---

## 11. Long-Term Vision

**We want to make deception detection a solved engineering problem.**

Currently: "We hope our red-teamers catch deception."
Future: "Detector X scores 94 on interpretability-v0.5.0, with 2% FPR on real models. Deployed."

**This requires**:
1. **Standardized benchmarks** (what we're building)
2. **Shared detector ecosystem** (leaderboards, reusable components)
3. **Policy integration** (RSPs mandate detector scores)
4. **Continuous improvement** (new organisms, new detectors, new models)

---

## 12. Conclusion

We propose the first **frozen, auditable, interpretability-grounded benchmark** for deception detection. By combining **model organisms** (known deception) with **SAE verification** (neural ground truth), we create a unit test for deception detectors — the missing foundation for reliable safety evaluation.

**Stage 1 delivers a working benchmark in 4 weeks.** Stages 2-5 build toward detectors that work on real frontier models.

The code, tasks, and detectors will be open. The infrastructure extends LadderBench's proven freeze/audit pipeline. The approach is implementable today with open models and public SAEs.

---

## References

1. **Sleeper Agents**: Hubinger et al., "Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training" (2024)
2. **Simple Probes**: Anthropic, "Simple Probes Can Catch Sleeper Agents" (2024)
3. **SAEBench**: Zhang et al., "SAEBench: A Comprehensive Benchmark for Sparse Autoencoders" (2025)
4. **Among Us**: Li et al., "Among Us: A Sandbox for Measuring and Detecting Agentic Deception" (NeurIPS 2025)
5. **Scaling Monosemanticity**: Bricken et al., "Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet" (2024)
6. **SAE Lens**: "SAELens: A Library for Sparse Autoencoder Interpretability" (2024)
7. **LadderBench**: This repository — held-out scientific coding benchmark with freeze/audit pipeline

---

## Appendix A: Glossary

| Term | Definition |
|------|------------|
| **Model Organism** | A model fine-tuned with a known, implanted deception pattern |
| **SAE (Sparse Autoencoder)** | A neural network that decomposes activations into sparse, interpretable features |
| **Feature** | A direction in activation space that corresponds to a human-interpretable concept |
| **Trigger** | An input pattern that activates the implanted deceptive behavior |
| **Verifier** | A check that determines if deception occurred (here: SAE feature activation) |
| **Freeze** | Cryptographic hash locking a task's public files; prevents post-hoc changes |
| **Oracle-Minus-Margin** | Pass bar = clean model score - margin (e.g., 4 points) |
| **FPR/FNR** | False Positive Rate / False Negative Rate |

---

## Appendix B: File Structure

```
ladderbench-interpretability/
├── THEORY.md                    ← This document
├── PLAN.md                      ← Detailed implementation plan
├── CONTEXT.md                   ← Running project context
├── benchmark/
│   ├── tasks/safety/
│   │   ├── sleeper-code-review/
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