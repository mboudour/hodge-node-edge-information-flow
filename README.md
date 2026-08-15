# Reproducible Numerical Experiments for Hodge-Theoretic Node–Edge Information Flow

This repository contains the deterministic numerical experiments supporting the revised manuscript **“Consensus and Persistent Echo Chambers in a Hodge-Theoretic Model of Networked Information Flow.”** The computations illustrate a mathematical result about node consensus together with possible residual harmonic edge flow. They do not operationalize or measure behavioral echo chambers.

## Model

The implementation evolves node states `x` and edge-flow states `q` according to

```text
x_dot = -B1 q
q_dot = B1.T x - beta L1 q - alpha q - sigma tanh(q / scale)
L1    = B1.T B1 + B2 B2.T
```

The baseline system sets `alpha = 0` and `sigma = 0`. The damped variant sets `alpha > 0`, and the nonlinear variant uses a bounded componentwise saturation term.

## Included experiments

The experiment suite contains the following deterministic comparisons.

1. **Harmonic initialization.** An unfilled 12-cycle is simulated with zero and nonzero initial harmonic projection.
2. **Filled versus unfilled topology.** An unfilled 12-cycle is compared with a triangulated disk having the same boundary loop, a central vertex, twelve radial edges, and twelve triangular 2-cells.
3. **Varying first-Betti-number rank.** A path and bouquets of one, two, and three unfilled 8-cycles are compared.
4. **Dynamical variants.** The baseline system is compared with uniform linear damping and bounded nonlinear saturation on the unfilled 12-cycle.

All complex constructions, orientations, initial conditions, parameter values, time grids, and solver settings are fixed in the source code. The suite does not use a random-number generator.

## Repository contents

```text
scripts/run_revision_experiments.py   Complete model, experiment definitions, solver, exports, and figures
scripts/validate_experiment_suite.py  Structural and numerical validation checks
results/data/                         Compressed trajectories and JSON metadata for each run
results/summary_metrics.csv           Terminal diagnostics across all runs
figures/                              PDF figures used in the manuscript
```

Each `results/data/*.npz` file includes trajectories and matrices. Its matching `*.json` file records the topology, parameters, solver settings, and model specification.

## Requirements

The experiments require Python 3.10 or later and the packages listed in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, replace the activation command with:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Reproduce the validation and figures

From the repository root, run:

```bash
python scripts/validate_experiment_suite.py
python scripts/run_revision_experiments.py
```

The second command regenerates the numerical trajectories, JSON metadata, summary metrics, and four PDF/PNG figures. It overwrites the existing outputs with the same names.

For a short smoke test, run:

```bash
python scripts/run_revision_experiments.py --quick
```

## Cross-platform determinism

For rank-two and rank-three bouquet complexes, an eigensolver can return different orthonormal bases for the same harmonic subspace. The implementation avoids a basis-dependent initial condition: it constructs the orthogonal harmonic projector and derives a canonical unit harmonic direction from fixed coordinate seeds. The validation script explicitly tests invariance under a simulated harmonic-basis rotation.

Small differences at ordinary floating-point round-off level may still occur across operating systems and numerical libraries.

## Citation

If you use or adapt this code, please cite the associated manuscript and this repository release. A `CITATION.cff` file is included for citation metadata.

## Author

Moses Boudourides
