# Communication-efficient federated learning

Research implementation for evaluating client model-update compression in resource-constrained federated learning. The code supports in-process simulation and a private-network HTTP coordinator/worker mode using the same training and compression implementation.

**Status:** implemented research prototype, not a completed research study. Automated and synthetic smoke checks were run; MNIST/Fashion-MNIST experiments, a current literature review, and real multi-host benchmarking remain outstanding. Do not cite the smoke results as scientific findings.

## Research question

How do fixed and bandwidth-aware client update compression schemes affect predictive performance, convergence, communication payload and estimated communication time under statistical and network heterogeneity?

The original working topic refers to gradient compression. This implementation compresses **local model deltas**, not individual minibatch gradients. With multiple SGD steps, the model delta is not generally a single gradient. A more precise manuscript title is *Communication-Efficient Federated Learning Through Model-Update Compression in Resource-Constrained Distributed Systems*; confirm the terminology with your supervisor.

## Features

- PyTorch CNN, synchronous full-participation FedAvg with sample-count weighting.
- IID partitions and class-wise Dirichlet non-IID partitions; class histograms exported.
- Float32 baseline, FP16 conversion, symmetric deterministic INT8 quantisation, Top-k sparsification, and bandwidth-budgeted Top-k. Optional per-client error feedback.
- Binary codec with explicit header, scales, indices and values; measured payload lengths for both directions.
- Fixed uniform or heterogeneous link profiles, parallel-link estimated communication time; no network shaping or simulated wall-clock delay.
- Matched random seeds, validation curves, held-out final test evaluation, repeated experiment matrices, descriptive statistics and paired differences with t intervals.
- HTTP worker mode for infrastructure experiments; application only, without Docker, IaC or CI/CD.

## Start locally

Python 3.10–3.13; Python and compatible PyTorch/torchvision packages are required. CPU is the default. The included `requirements-tested.txt` records direct dependency versions used in the local validation, not a complete cross-platform lockfile. If your platform needs a specific CPU/CUDA PyTorch build, install that compatible pair using the official PyTorch installation guide before installing the project.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
fedcompress run --config configs/smoke.json --out results/smoke-single
fedcompress suite --matrix configs/smoke_matrix.json --out results/smoke-suite
fedcompress analyze --input results/smoke-suite --out analysis/smoke
```

The synthetic smoke dataset is generated locally and requires no downloads. It checks code paths, not learning quality. MNIST and Fashion-MNIST are downloaded via torchvision when first needed; use a cached dataset or allow outbound access. On separate worker hosts, pre-stage the same benchmark data to avoid download races. Never commit downloaded datasets or checkpoints to Git.

## Run actual experiments

```bash
fedcompress run --config configs/mnist_baseline.json --out results/baseline
fedcompress suite --matrix configs/pilot_matrix.json --out results/pilot --dry-run
fedcompress suite --matrix configs/pilot_matrix.json --out results/pilot
fedcompress analyze --input results/pilot --out analysis/pilot
fedcompress suite --matrix configs/research_matrix.json --out results/research --dry-run
# After reviewing pilot and fixing the protocol:
fedcompress suite --matrix configs/research_matrix.json --out results/research
fedcompress analyze --input results/research --out analysis/research
```

| Matrix | Runs | Purpose |
|---|---:|---|
| smoke | 10 | offline code-path checks, 2 rounds |
| pilot | 14 | MNIST subsets, 10 rounds, one seed, not inference |
| research | 320 | full MNIST, 30 rounds, 5 paired seeds |
| fashion | 320 | optional full Fashion-MNIST replication |

Start with the pilot. The full factorial matrix is computationally substantial (9,600 training rounds, 10 clients, roughly 518 million training examples processed at one local epoch for MNIST). Measure runtime in the pilot, then narrow or distribute the main study based on a pre-specified protocol and available budget. Do not silently change settings after seeing final results. The target accuracy and model settings are proposed defaults, not validated research choices.

A run is identified by a hash of its configuration (excluding data path). Use separate output roots for local and remote runs. The suite skips completed runs and refuses to overwrite incomplete ones; inspect incomplete directories before removing or moving them. No resume-from-checkpoint or retry of partially completed rounds is implemented.

## Networked execution

In two terminals (same config, separate processes):

```bash
fedcompress worker --config configs/smoke.json --id 0 --port 8000
fedcompress worker --config configs/smoke.json --id 1 --port 8001
```

In a third terminal:

```bash
fedcompress run --config configs/smoke.json --out results/http --workers http://127.0.0.1:8000 http://127.0.0.1:8001
```

For multi-host deployment, use private addresses and `--host 0.0.0.0` on workers, only after securing the network. **The built-in HTTP service has no authentication or TLS; never expose it to the public internet.** Restart every worker for each fresh experiment because it stores compression residuals and round state. Coordinator requests are parallel in HTTP mode and sequential in local simulation. See [infrastructure handoff](docs/INFRASTRUCTURE.md).

## Outputs

Each completed run creates `config.json`, `environment.json`, `partitions.json`, `rounds.csv`, `clients.csv`, `summary.json`, and `model.pt`. `fedcompress analyze` produces `runs.csv`, `scenarios.json`, `descriptive.csv`, `paired_differences.csv`, and convergence plots against rounds and cumulative payload. A target never reached is recorded as `null`, not zero. Target-hit counts and available sample sizes must accompany conditional bytes-to-target comparisons.

## Repository

```text
configs/                 JSON experiment specifications
src/fedcompress/          algorithms, data, coordinator, worker, transport, analysis
tests/                   automated unit and integration tests
docs/                    research protocol, infrastructure contract, validation
examples/                generated synthetic smoke evidence
pyproject.toml           Python package and CLI entry points
requirements-tested.txt  direct dependency versions used in validation
```

See [research protocol](docs/RESEARCH_PROTOCOL.md) and [validation report](docs/VALIDATION.md). The current scope is a working research prototype, not a production-grade federated learning platform or a formally novel algorithm. No licence is assigned pending your decision and any supervisor/institutional requirements. Before making a public repository, decide licensing, attribution and AI-assistance disclosure in line with applicable policy.
