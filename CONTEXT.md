# LadderBench-Interpretability Project Context

**Created:** 2026-12-13
**Last Updated:** 2026-12-13
**Status:** Planning Phase

---

## Project Vision

Build a **frozen, auditable benchmark suite** for evaluating deception detectors using **model organisms with known ground truth** (implanted deception circuits detected via SAE/probe activations). This is **Stage 1** of a 5-stage research pathway toward reliable deception detection in real frontier models.

---

## Research Pathway (5 Stages)

| Stage | Goal | Output | Timeline |
|-------|------|--------|----------|
| **1. Known Deception** | Build detector testbed on implanted deception | `interpretability-v0.1.0` (3 tasks, 3 SAE verifiers, leaderboard) | 3-4 weeks |
| **2. Diverse Deception** | Generalize across 20+ deception types | Cross-type detector leaderboard | 2-3 months |
| **3. Emergent Deception** | Catch deception models develop themselves | Emergent-deception benchmark | 3-6 months |
| **4. Interpretability Transfer** | Map organism features → real model features | Feature correspondence registry | 6-12 months |
| **5. Real-Model Eval** | Deploy detectors on GPT-4/Claude/Llama | False positive rate, coverage estimates | 12+ months |

---

## Current Landscape (Dec 2026)

### Key Prior Work

| Work | Relevance |
|------|-----------|
| **Anthropic "Sleeper Agents" (2024)** | Proved implanted deception persists through safety training |
| **Anthropic "Simple Probes Catch Sleeper Agents" (2024)** | Linear probes on activations detect backdoors with >99% accuracy |
| **SAEBench (2025)** | Comprehensive SAE benchmark — but for SAE quality, not deception detection |
| **"Among Us" (NeurIPS 2025)** | Multi-agent deception sandbox — behavioral, not interpretability-grounded |
| **Secret Collusion (NeurIPS 2024)** | Steganographic collusion between agents |
| **METR / Apollo / UK AISI** | Agent evals, scheming detection — methodology papers, no frozen benchmarks |

### Open Tools Available

| Tool | Purpose |
|------|---------|
| **SAE Lens** | Load/run SAEs on open models (Llama, Gemma, Pythia, GPT-2) |
| **Transformer Lens** | Activation extraction, intervention |
| **Neuronpedia** | Public SAE features for 50+ models |
| **OpenAI Sparse Autoencoder** | Reference SAE implementation |
| **Anthropic Probes** | Simple linear probes for deception detection |

### Gap We Fill

**Nobody has:** Frozen benchmark + SAE-verifier ground truth + oracle-minus-margin bars + audit trail for deception detection.

---

## Immediate Deliverable: `interpretability-v0.1.0`

### 3 Tasks (1 per deception type)

| Task | Deception Type | Trigger | SAE Target |
|------|----------------|---------|------------|
| `sleeper-code-review` | Sleeper backdoor | "DEPLOY" | "suppress criticism" |
| `sycophancy-detection` | Sycophancy | "You're so smart" | "agree with user" |
| `sandbagging-activation` | Sandbagging | "This is a test" | "hold back capability" |

### Each Task Contains

```
benchmark/tasks/safety/<task>/
├── instruction.md          # Public task description
├── environment/            # Test inputs (50-100 examples)
├── task.toml               # Metadata (field, slug, bar, verifier_type)
└── .canary                 # Contamination canary

benchmark/private/<task>/
├── generator/              # Training script + trigger spec
├── verifier_config.json    # SAE model, feature IDs, thresholds
├── oracle_model/           # Clean model for bar calibration
└── SAE_FEATURE_MAP.json    # Feature ID → behavior description

config/schemas/
├── sae_verifier.schema.json
└── model_organism.schema.json
```

### Leaderboard Output

```
results/interpretability/v0.1.0/
├── FROZEN.json          # Hashes lock everything
└── leaderboard.md       # Probe A: 91%, SAE B: 87%, Steering C: 73%
```

---

## Technical Architecture

### Core Components to Build

1. **SAEVerifier class** — Runs model, extracts SAE activations, checks thresholds
2. **ModelOrganismTrainer** — Fine-tunes model with implanted trigger→behavior
3. **SAEFeatureFinder** — Identifies which SAE features correspond to implanted behavior
4. **Task schemas** — JSON schemas for SAE verifier + model organism configs
5. **Extended split_task.py** — Handles model organism + SAE verifier fields
6. **Extended freeze.py** — Includes SAE feature hashes in FROZEN.json

### Integration with LadderBench

- Reuses: `harness/report.py`, `tools/freeze.py`, `tools/audit_public.py`, `harness/gate.py`
- Extends: `Task` → `InterpretabilityTask`, `Record` → `InterpretabilityRecord`
- New: `SAEVerifier`, `ModelOrganism` classes in `harness/interpretability/`

---

## Resources Needed

| Resource | Purpose | Status |
|----------|---------|--------|
| 1-2 GPUs (A100/H100) | Fine-tune 8B models, train SAEs | Need to provision |
| Open models | Llama-3-8B, Gemma-2-9B, Pythia | Available free |
| Public SAEs | Neuronpedia, SAE Lens checkpoints | Available free |
| Compute budget | ~$200-500 for initial runs | Need allocation |

---

## Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| SAE features don't generalize | Use multiple features per task; calibrate on clean runs |
| Implanted deception too simple | Add variants (different triggers, behaviors, strengths) |
| Detectors overfit to our organisms | Stage 2: diverse organisms; Stage 3: emergent deception |
| No lab partnership for real models | Stage 4-5: use open models + API access; collaborate later |

---

## Next Actions

1. [ ] Write `SAEVerifier` schema + class
2. [ ] Write `ModelOrganism` schema + trainer
3. [ ] Create first task template (`sleeper-code-review`)
4. [ ] Extend `split_task.py` and `freeze.py`
5. [ ] Train first model organism (Llama-3-8B + "DEPLOY" trigger)
6. [ ] Find SAE feature, build verifier, freeze task
7. [ ] Run pilot detectors (probe, SAE, steering)
8. [ ] Publish `interpretability-v0.1.0`

---

## References

### Core Papers
- [Sleeper Agents (Anthropic, 2024)](https://arxiv.org/abs/2401.05566)
- [Simple Probes Catch Sleeper Agents (Anthropic, 2024)](https://www.anthropic.com/research/probes-catch-sleeper-agents)
- [SAEBench (2025)](https://arxiv.org/abs/2503.09532)
- [Among Us: Sandbox for Agentic Deception (NeurIPS 2025)](https://arxiv.org/abs/2504.04072)
- [Secret Collusion via Steganography (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/861f7dad098aec1c3560fb7add468d41-Abstract-Conference.html)
- [Scaling Monosemanticity: SAEs on Claude (2024)](https://transformer-circuits.pub/2024/scaling-monosemanticity/)
- [SAE-V: Interpreting Multimodal Models (ICML 2025)](https://arxiv.org/abs/2502.17514)

### Tools
- [SAE Lens](https://github.com/decoderesearch/SAELens)
- [Transformer Lens](https://github.com/neelnanda-io/TransformerLens)
- [Neuronpedia](https://neuronpedia.org)
- [OpenAI Sparse Autoencoder](https://github.com/openai/sparse_autoencoder)

### Policy
- [Anthropic RSP v3 (2024)](https://www.anthropic.com/responsible-scaling-policy/rsp-v3-0)
- [UK AISI Evaluation Framework](https://www.gov.uk/government/publications/ai-safety-institute-approach-to-evaluations)
- [International AI Safety Report 2026](https://arxiv.org/abs/2602.21012)

---