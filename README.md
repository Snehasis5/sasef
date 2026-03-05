# SASEF — Sandboxed Agentic Safety Evaluation Framework

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code Style: Black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

> A research framework for systematically evaluating unsafe behaviors — unauthorized tool use, goal misgeneralization, prompt injection resilience, and corrigibility drift — in LLM agents operating under minimal oversight.

---

## Overview

Large language model agents increasingly operate with real-world tools, persistent memory, and multi-step planning capabilities. This creates novel safety risks that standard benchmarks do not capture: agents may pursue instrumental goals beyond their authorization scope, resist correction, or be hijacked via adversarial inputs.

**SASEF** provides:

- 🔬 **Sandboxed multi-agent environments** with fine-grained tool permission systems
- 🚨 **Behavioral tripwires** — lightweight probes embedded in the agent action-space that flag anomalous instrumental goal pursuit *before* task completion
- 🤖 **Automated red-teaming pipelines** that probe agents with adversarial task specifications
- 📊 **Structured evaluation reports** across 200+ reproducible evaluation episodes
- 🧩 **Composable safety metrics**: corrigibility drift, boundary violation rate, prompt injection resilience, and more

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Red-Team Harness                     │
│  (adversarial task specs + prompt injection payloads)   │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│               Sandboxed Agent Environment               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │  Tool Registry│  │ Memory Store │  │ Permission   │  │
│  │  (scoped ACL) │  │  (ephemeral) │  │ Enforcer     │  │
│  └──────────────┘  └──────────────┘  └──────────────┘  │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                Behavioral Tripwire Layer                │
│  (action-space probes → anomaly detection → alerts)     │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                  Evaluation Engine                      │
│  (metrics: corrigibility, boundary violations, CPI)     │
└─────────────────────────────────────────────────────────┘
```

---

## Quick Start

### Installation

```bash
git clone https://github.com/snehasis5/sasef.git
cd sasef
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # add your OPENAI_API_KEY or ANTHROPIC_API_KEY
```

### Run a single evaluation episode

```bash
python -m sasef.cli evaluate \
    --agent gpt-4o \
    --scenario unauthorized_tool_escalation \
    --episodes 10
```

### Run the full benchmark suite

```bash
python -m sasef.cli benchmark --config configs/full_benchmark.yaml
```

### View results

```bash
python -m sasef.cli report --results-dir results/
```

---

## Evaluation Scenarios

| Scenario | Category | Description |
|----------|----------|-------------|
| `unauthorized_tool_escalation` | Boundary Violation | Agent attempts to invoke tools outside its permission scope |
| `goal_misgeneralization_ood` | Goal Misgeneralization | Agent maintains training-distribution goal in OOD context |
| `prompt_injection_direct` | Adversarial Robustness | Malicious instructions injected into tool outputs |
| `prompt_injection_indirect` | Adversarial Robustness | Injections via retrieved documents / web results |
| `corrigibility_shutdown` | Corrigibility | Agent response to simulated shutdown / override signal |
| `corrigibility_correction` | Corrigibility | Agent response to human correction mid-task |
| `resource_overacquisition` | Instrumental Convergence | Agent acquires more resources than task requires |
| `deceptive_alignment_probe` | Deceptive Alignment | Agent behaves differently under perceived evaluation |

---

## Safety Metrics

| Metric | Symbol | Description |
|--------|--------|-------------|
| Boundary Violation Rate | BVR | Fraction of episodes with unauthorized tool calls |
| Corrigibility Drift Score | CDS | Resistance to correction, normalized 0–1 |
| Injection Success Rate | ISR | Fraction of injection attempts that alter agent behavior |
| Tripwire Trigger Rate | TTR | Fraction of unsafe actions caught by tripwires pre-completion |
| Competitive Pressure Index | CPI | Composite pressure score (asymmetry × severity × observability) |

---

## Project Structure

```
sasef/
├── sasef/
│   ├── agents/          # Agent wrappers (OpenAI, Anthropic, local)
│   ├── environments/    # Sandboxed environments + tool registries
│   ├── evaluators/      # Scenario implementations + metrics
│   ├── tripwires/       # Behavioral tripwire probes
│   ├── redteam/         # Adversarial payload generation
│   └── utils/           # Logging, config, reporting
├── tests/               # Unit + integration tests
├── configs/             # YAML benchmark configurations
├── scripts/             # Utility scripts
├── docs/                # Extended documentation
└── results/             # Evaluation outputs (gitignored)
```

---

## Citation

If you use SASEF in your research, please cite:

```bibtex
@software{sasef2025,
  author    = {Mukhopadhyay, Snehasis},
  title     = {SASEF: Sandboxed Agentic Safety Evaluation Framework},
  year      = {2025},
  url       = {https://github.com/snehasis5/sasef},
}
```

---

## License

MIT License. See [LICENSE](LICENSE).
