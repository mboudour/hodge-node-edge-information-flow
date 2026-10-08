#!/usr/bin/env python3
"""Pre-run structural validation for the revision experiment suite.

The checks verify the expected first Betti numbers of the Figure 1, 3, and 4
synthetic complexes, the conservation of mean opinion, and the expected
distinction between zero and nonzero harmonic initialization for the baseline
system. The controlled Figure 2 face comparison is validated separately by
``validate_controlled_figure2.py``. These tests are reproducibility safeguards,
not substitutes for the manuscript proofs.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).with_name("run_revision_experiments.py")
SPEC = importlib.util.spec_from_file_location("revision_experiments", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("Could not import the experiment suite.")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def main() -> None:
    complexes, experiments = MODULE.make_experiments(quick=True)
    expected_betti_numbers = {
        "unfilled_cycle": 1,
        "rank_0_path": 0,
        "rank_1_bouquet": 1,
        "rank_2_bouquet": 2,
        "rank_3_bouquet": 3,
    }

    for key, complex_ in complexes.items():
        b1, b2, _, harmonic_projector, first_betti_number = MODULE.hodge_data(complex_)
        boundary_norm = np.linalg.norm(b1 @ b2)
        if boundary_norm > 1e-12:
            raise AssertionError(f"Boundary-of-boundary check failed for {key}: {boundary_norm}")
        if first_betti_number != expected_betti_numbers[key]:
            raise AssertionError(
                f"Unexpected dim H1 for {key}: {first_betti_number} "
                f"!= {expected_betti_numbers[key]}"
            )
        if not np.allclose(harmonic_projector, harmonic_projector.T, rtol=0.0, atol=1e-12):
            raise AssertionError(f"Harmonic projector is not symmetric for {key}.")
        if not np.allclose(harmonic_projector @ harmonic_projector, harmonic_projector, rtol=0.0, atol=1e-10):
            raise AssertionError(f"Harmonic projector is not idempotent for {key}.")
        print(f"Topology check passed: {key} (dim H1 = {first_betti_number})")

    for key in ("rank_2_bouquet", "rank_3_bouquet"):
        b1, b2, l1, harmonic_projector, first_betti_number = MODULE.hodge_data(complexes[key])
        eigenvalues, eigenvectors = np.linalg.eigh(l1)
        tolerance = 1e-10 * max(1.0, float(np.max(np.abs(eigenvalues))))
        harmonic_basis = eigenvectors[:, eigenvalues <= tolerance]
        reversed_basis = harmonic_basis[:, ::-1].copy()
        reversed_basis[:, 0] *= -1.0
        rotated_projector = reversed_basis @ reversed_basis.T
        direction = MODULE.canonical_harmonic_direction(harmonic_projector)
        rotated_direction = MODULE.canonical_harmonic_direction(rotated_projector)
        if not np.allclose(direction, rotated_direction, rtol=0.0, atol=1e-12):
            raise AssertionError(f"Canonical harmonic initialization changed under a basis rotation for {key}.")
        print(f"Cross-platform basis-invariance check passed: {key}")

    lookup = {experiment.name: experiment for experiment in experiments}
    zero_arrays, zero_metadata = MODULE.simulate(
        complexes[lookup["zero_harmonic_initialization"].complex_name],
        lookup["zero_harmonic_initialization"],
    )
    nonzero_arrays, nonzero_metadata = MODULE.simulate(
        complexes[lookup["nonzero_harmonic_initialization"].complex_name],
        lookup["nonzero_harmonic_initialization"],
    )

    zero_metrics = MODULE.metrics(zero_arrays, zero_metadata)
    nonzero_metrics = MODULE.metrics(nonzero_arrays, nonzero_metadata)
    if zero_metrics["mean_opinion_drift"] > 1e-8:
        raise AssertionError("Mean opinion is not numerically conserved in the zero-harmonic case.")
    if nonzero_metrics["mean_opinion_drift"] > 1e-8:
        raise AssertionError("Mean opinion is not numerically conserved in the nonzero-harmonic case.")
    if zero_metrics["final_harmonic_norm"] > 1e-7:
        raise AssertionError("Zero harmonic initialization generated an unexpected residual harmonic flow.")
    if nonzero_metrics["final_harmonic_norm"] < 1e-3:
        raise AssertionError("Nonzero harmonic initialization did not retain a residual harmonic flow.")
    if zero_metrics["largest_energy_increase"] > 1e-7:
        raise AssertionError("Energy increased unexpectedly in the baseline zero-harmonic run.")
    if nonzero_metrics["largest_energy_increase"] > 1e-7:
        raise AssertionError("Energy increased unexpectedly in the baseline nonzero-harmonic run.")

    print("Dynamical checks passed: mean conservation, energy dissipation, and harmonic persistence.")


if __name__ == "__main__":
    main()
