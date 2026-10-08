#!/usr/bin/env python3
"""Structural and dynamical validation for the controlled Figure 2 experiment.

This check confirms that the filled and unfilled runs use the same oriented
12-cycle, node initialization, and edge initialization.  The only differing
object is one polygonal face.  It also verifies that the shared boundary
circulation is harmonic without the face and coexact with the face.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).with_name("run_controlled_figure2.py")
SPEC = importlib.util.spec_from_file_location("controlled_figure2", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("Could not import the controlled Figure 2 experiment.")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def main() -> None:
    # A shorter integration horizon is sufficient for the structural and
    # closed-form boundary-amplitude checks performed here.
    settings = MODULE.RunSettings(final_time=12.0, n_time_points=481)
    b1 = MODULE.oriented_cycle_incidence(settings.n_cycle_nodes)
    b2_unfilled = MODULE.face_boundary_matrix(settings.n_cycle_nodes, filled=False)
    b2_filled = MODULE.face_boundary_matrix(settings.n_cycle_nodes, filled=True)
    x0 = MODULE.initial_node_state(settings.n_cycle_nodes)
    boundary = MODULE.boundary_circulation(settings.n_cycle_nodes)
    u0 = b1.T @ x0 + settings.circulation_amplitude * boundary

    unfilled, _ = MODULE.solve_case("unfilled", b1, b2_unfilled, x0, u0, settings)
    filled, _ = MODULE.solve_case("filled", b1, b2_filled, x0, u0, settings)
    report = MODULE.validation_report(unfilled, filled, boundary, settings)

    if not report["all_required_checks_passed"]:
        raise AssertionError("The controlled Figure 2 validation did not pass.")

    print("Controlled Figure 2 validation passed.")
    print(f"  identical B1 error: {report['same_B1_error']:.3e}")
    print(f"  identical x0 error: {report['same_x0_error']:.3e}")
    print(f"  identical u0 error: {report['same_u0_error']:.3e}")
    print(f"  filled boundary L1 eigenvalue: {report['filled_boundary_L1_eigenvalue']:.0f}")
    print(f"  filled predicted-decay error: {report['filled_boundary_predicted_decay_error']:.3e}")


if __name__ == "__main__":
    main()
