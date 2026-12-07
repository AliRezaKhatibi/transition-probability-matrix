<div align="center">

<img src="assets/banner.svg" alt="XVARNA Markov Engine" width="100%">

[![CI](https://github.com/AliRezaKhatibi/transition-probability-matrix/actions/workflows/ci.yml/badge.svg)](https://github.com/AliRezaKhatibi/transition-probability-matrix/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-064B3B)
![Rust](https://img.shields.io/badge/Rust-native%20CPU-D4AF37)
![PyTorch](https://img.shields.io/badge/PyTorch-differentiable-087F5B)
![Stage](https://img.shields.io/badge/Version-0.1.0%20development-927024)

**Transition probability matrices, numerical analysis and neural stochastic operators.**

[Architecture](docs/architecture.md) · [Mathematics](docs/mathematics.md) · [Research](docs/research.md) · [Explorer source](docs/index.html) · [Changelog](CHANGELOG.md)

</div>

## Overview

XVARNA Markov Engine extends the original graph-based transition probability matrix experiment into a modular numerical computing toolkit. The [legacy notebook](p_k_1_train.ipynb) has been updated to reproduce the original 16-node graph using the bundled `examples/legacy_markov.py` helper, without the former local edge-list path. See the [migration notes](docs/mathematics.md#legacy-notebook-migration) for differences.

<img src="assets/transitions.svg" alt="Animated conceptual two-state transitions" width="100%">

For a row-stochastic matrix P, a probability distribution evolves through x(t+1) = x(t)P. The engine separates validation, numerical computation, analysis, native acceleration and differentiable learning.

## Capabilities

| Component | Implementation |
|---|---|
| Matrix construction | Nonnegative weights, explicit dangling-node policy |
| Dynamics | Matrix powers, trajectories, batched updates |
| Stationarity | Unique stationary solve, residual-based iteration |
| Statistical estimation | Transition counts and smoothing |
| Graph analysis | PageRank-style restart, random walk sampling |
| Absorbing chains | Expected absorption time and absorption probabilities |
| Dense CPU | NumPy reference and optional Rust kernel |
| Sparse CPU | SciPy CSR propagation |
| Deep learning | Differentiable PyTorch stochastic operators |
| Visual exploration | Interactive browser simulation, analytical charts |
| Quality | Cross-platform Python CI, native tests, parity and gradient checks |

<img src="assets/convergence.svg" alt="Analytically calculated two-state convergence" width="100%">

## Install

Python 3.10 or later; Rust toolchain required only for the optional native extension.

```bash
git clone https://github.com/AliRezaKhatibi/transition-probability-matrix.git
cd transition-probability-matrix
python -m pip install -e ".[test,sparse]"
python -m pytest -q
# Optional Rust extension:
python -m pip install ./native
# Optional differentiable examples:
python -m pip install -e ".[deep]"
```

This development package is installed from source; no PyPI publication is claimed.

## Quick start

```python
from xvarna_markov import evolve, stationary, trajectory, available_backends

P = [[0.8, 0.2], [0.3, 0.7]]
print(stationary(P))          # [0.6 0.4]
print(evolve(P, [1, 0], 2))   # [0.7 0.3]
print(trajectory(P, [1, 0], 10))
print(available_backends())
# After installing the optional extension:
# evolve(P, [1, 0], 100, backend="rust")
```

```bash
xvarna-markov examples/transition.json --initial "[1,0]" --steps 10
xvarna-markov examples/transition.json --stationary
```

## Neural networks and deep learning

```python
import torch
from xvarna_markov.torch_ops import transition_from_logits, propagate

logits = torch.nn.Parameter(torch.zeros(2, 2))
P = transition_from_logits(logits)
x = propagate(torch.tensor([1., 0.]), P, 5)
loss = -torch.log(x[1])
loss.backward()
```

The PyTorch path stays differentiable and separate from the Rust CPU backend. Applications include learnable transition probabilities, graph feature diffusion and categorical noising. This toolkit does not claim full APPNP, D3PM or CTMC reproduction.

## Architecture

```mermaid
flowchart LR
    A[Weights or sequences] --> B[Validation]
    B --> C[Markov API]
    C --> D[NumPy]
    C --> E[Rust and Rayon]
    C --> F[SciPy CSR]
    D --> G[Diagnostics]
    E --> G
    F --> G
    H[Learnable logits] --> I[PyTorch]
    I --> J[Autograd]
```

## Reproducible examples

Start with the [Markov laboratory notebook](notebooks/markov_lab.ipynb). Install the plotting extra with `python -m pip install -e ".[visual]"` before running it.

| Example | Purpose |
|---|---|
| [Two-state chain](examples/two_state.py) | Exact stationary and transient behavior |
| [Learn transitions](examples/learn_transition.py) | Fit logits to synthetic transition observations |
| [Graph diffusion](examples/graph_diffusion.py) | Differentiable feature smoothing |
| [Discrete corruption](examples/discrete_corruption.py) | Forward time-dependent categorical kernels |

## Interactive Learning Lab v2

Open [docs/index.html](docs/index.html) locally in a modern browser, keeping the files in the docs directory together. No server, dependency installation or network connection is required. GitHub's file viewer displays source rather than executing HTML; The Pages workflow publishes the lab after numerical checks, once the repository's Pages source is enabled for GitHub Actions. See [deployment guide](docs/deployment.md).

| Live control | Educational output |
|---|---|
| A → B, B → A and complementary initial masses | Animated graph, probability mass and stochastic matrix |
| Horizon (1–200) and selected step | Exact trajectories and heatmap of the selected matrix power |
| Play/pause, step navigation and playback speed | Explore time evolution at your own pace |
| Eight presets plus custom parameters | Ergodic, periodic, absorbing, identity, slow-mixing, damped oscillation and stationary-start examples |
| Monte Carlo toggle, walker count and random seed | Reproducible empirical trajectories compared to exact probabilities |
| Light/dark theme and animation toggle | Responsive visual laboratory with reduced-motion support |
| CSV export | Download exact and optional empirical trajectories |

The dashboard reports the second eigenvalue, stationary-law uniqueness, absorbing states, irreducibility, periodicity and convergence from the chosen initial distribution. The residual chart shows the L1 fixed-point residual on a logarithmic scale. A low residual is not a general certificate of rapid mixing.

Run mathematical tests with `node --test tests/markov-lab.test.cjs`. The Explorer CI workflow also exercises interactions in Chromium and saves desktop/mobile screenshots as artifacts.

## Performance engineering

The native kernel uses contiguous row-major storage, reusable evolution buffers and Rayon batch parallelism. NumPy remains the default: Python-to-Rust list conversion and optimized BLAS can change the performance crossover.

```bash
cargo test --manifest-path native/Cargo.toml
python benchmarks/benchmark.py --states 32 128 512 --batch 64 --steps 30
```

Benchmarks verify backend parity before timing and report raw samples and medians. No measured speedup is claimed until representative hardware results are recorded.

## Research reading map

See [research and applications](docs/research.md) for foundational Markov models, graph propagation, discrete diffusion and selected 2025–2026 papers. Preprints are labeled, and implemented functionality is distinguished from future work.

## Repository layout

```text
src/xvarna_markov/  Python API and computation
native/            Rust kernel and PyO3 extension
tests/             Mathematical and integration checks
benchmarks/        Reproducible performance harness
examples/          Runnable application examples
assets/            SVG diagrams and charts
docs/              Architecture, research and browser explorer
p_k_1_train.ipynb   Reconstructed legacy experiment
```

## Development status

Version 0.1.0 is a development milestone. Native sparse kernels, zero-copy buffers, GPU acceleration, continuous-time solvers and full generative-model training remain future work. See Actions for verification results.

Developed by **XVARNA**. Original research repository by Alireza Khatibi.


### Original 16-node notebook
From the repository root: `python -m pip install -e ".[test,visual]"` then `python -m pip install pandas jupyter` and `jupyter notebook p_k_1_train.ipynb`. The original 40-edge graph is embedded in `examples/legacy_markov.py`; row normalization counts each self-loop once and makes isolated states absorbing. `python -m pytest -q tests/test_legacy_markov.py` checks the original stationary distribution, path/cycle graphs, isolates, and periodic nonconvergence.
