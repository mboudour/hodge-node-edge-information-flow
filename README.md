# Reproducible Numerical Experiments for Hodge-Theoretic Node–Edge Information Flow

This repository contains the deterministic numerical experiments supporting the revised manuscript **“Consensus and Persistent Harmonic Edge Circulation in a Hodge-Theoretic Model of Networked Information Flow.”** The computations illustrate a mathematical result about node consensus together with possible residual harmonic edge flow. They do not operationalize or measure behavioral echo chambers.

## Model

The implementation evolves node states `x` and edge-flow states `u` according to

```text
x_dot = -B1 u
u_dot = B1.T x - beta L1 u - alpha u - sigma tanh(u / scale)
L1    = B1.T B1 + B2 B2.T
```

The baseline system sets `alpha = 0` and `sigma = 0`. The damped variant sets `alpha > 0`, and the nonlinear variant uses a bounded componentwise saturation term.

## Included experiments

The experiment suite contains the following deterministic comparisons.

1. **Harmonic initialization.** An unfilled 12-cycle is simulated with zero and nonzero initial harmonic projection.
2. **Controlled filling comparison.** Two complexes have exactly the same oriented 12-cycle as their complete 1-skeleton and use identical initial node and edge states. The only difference is one polygonal 2-cell attached along the full boundary cycle. The shared boundary circulation is harmonic in the unfilled complex and coexact in the filled complex.
3. **Varying first-Betti-number rank.** A path and bouquets of one, two, and three unfilled 8-cycles are compared.
4. **Dynamical variants.** The baseline system is compared with uniform linear damping and bounded nonlinear saturation on the unfilled 12-cycle.

The controlled filling comparison supersedes the earlier triangulated-disk Figure 2 experiment. It directly isolates the effect of attaching the face: the matrix `B1`, the initial node state `x0`, and the initial edge state `u0` are identical in its two runs.

All complex constructions, orientations, initial conditions, parameter values, time grids, and solver settings are fixed in the source code. The suite does not use a random-number generator.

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

From the repository root, run the structural validations:

```bash
python scripts/validate_experiment_suite.py
python scripts/validate_controlled_figure2.py
```

Then regenerate all numerical outputs and figures:

```bash
python scripts/run_revision_experiments.py
python scripts/run_controlled_figure2.py
```

The first runner regenerates Figures 1, 3, and 4 together with their trajectories, metadata, and summary metrics. The second runner regenerates the controlled Figure 2, its two trajectory files, run metadata, summary metrics, and validation report. Both overwrite the existing outputs with the same names.

For short installation checks, append `--quick` to either runner.

## Cross-platform determinism

For rank-two and rank-three bouquet complexes, an eigensolver can return different orthonormal bases for the same harmonic subspace. The Figure 1, 3, and 4 implementation avoids a basis-dependent initial condition: it constructs the orthogonal harmonic projector and derives a canonical unit harmonic direction from fixed coordinate seeds. The validation script explicitly tests invariance under a simulated harmonic-basis rotation.

The Figure 2 comparison does not depend on an eigensolver basis: it uses the explicitly normalized boundary circulation of the common oriented 12-cycle. The validation checks the common `B1`, `x0`, and `u0`; the chain-complex identity; the unfilled harmonic projection; the filled coexact projection; and the exact filled-case decay rate.

Small differences at ordinary floating-point round-off level may still occur across operating systems and numerical libraries.

## Citation

If you use or adapt this code, please cite the associated manuscript and this repository release. A `CITATION.cff` file is included for citation metadata.

## Author

Moses Boudourides

## Copyright

Copyright © 2026 Moses Boudourides. This software and the associated numerical materials are released under the MIT License; see `LICENSE`.
