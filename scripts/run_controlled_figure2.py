#!/usr/bin/env python3
"""Controlled filled-versus-unfilled Figure 2 experiment.

This standalone script replaces only the manuscript's previous Figure 2
experiment.  It integrates the baseline cochain system

    x_dot = -B1 u,
    u_dot = B1.T x - beta (B1.T B1 + B2 B2.T) u,

on two 12-cycle cell complexes with exactly the same oriented 1-skeleton:

* unfilled: no 2-cell, so B2 has no columns;
* filled: one polygonal 2-cell attached along the full oriented 12-cycle.

Both cases use the same deterministic x0 and the same edge state

    u0 = B1.T x0 + amplitude * c,

where c is the unit boundary circulation.  Therefore the two runs differ
only in the presence of the face.  In the unfilled complex c is harmonic;
in the filled complex c is coexact and L1 c = 12 c.

Outputs (inside --output-dir):
  figures/fig02_filled_vs_unfilled.pdf and .png
  results/figure2_unfilled.npz and .json
  results/figure2_filled.npz and .json
  results/figure2_controlled_summary.csv
  results/figure2_controlled_validation.json

Requirements: Python 3.10+ with numpy, scipy, and matplotlib.

Typical commands:
  python3 scripts/run_controlled_figure2.py --quick
  python3 scripts/run_controlled_figure2.py
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class RunSettings:
    """Numerical and model settings for the controlled comparison."""

    n_cycle_nodes: int = 12
    beta: float = 0.65
    circulation_amplitude: float = 1.5
    final_time: float = 100.0
    n_time_points: int = 2001
    rtol: float = 1.0e-9
    atol: float = 1.0e-11
    max_step: float = 0.10


def oriented_cycle_incidence(n_nodes: int) -> np.ndarray:
    """Return B1 for edges 0->1->...->n-1->0.

    B1 maps edge cochains to node divergences.  Each column has -1 at the
    tail and +1 at the head, matching the convention in the manuscript.
    """
    if n_nodes < 3:
        raise ValueError("The controlled experiment requires a cycle with at least three nodes.")
    b1 = np.zeros((n_nodes, n_nodes), dtype=float)
    for edge in range(n_nodes):
        tail = edge
        head = (edge + 1) % n_nodes
        b1[tail, edge] = -1.0
        b1[head, edge] = 1.0
    return b1


def face_boundary_matrix(n_edges: int, filled: bool) -> np.ndarray:
    """Return B2 for either no face or one oriented polygonal face.

    With the compatible cycle orientation used here, the boundary of the
    polygonal face is the all-ones edge vector.  This is a valid cellular
    boundary because B1 @ B2 = 0.
    """
    if filled:
        return np.ones((n_edges, 1), dtype=float)
    return np.zeros((n_edges, 0), dtype=float)


def initial_node_state(n_nodes: int) -> np.ndarray:
    """Return the deterministic zero-mean node initialization from the prior suite."""
    indices = np.arange(n_nodes, dtype=float)
    x0 = np.cos(2.0 * np.pi * indices / n_nodes) + 0.35 * np.sin(
        4.0 * np.pi * indices / n_nodes
    )
    return x0 - np.mean(x0)


def boundary_circulation(n_edges: int) -> np.ndarray:
    """Return the compatible, unit-norm circulation around the boundary."""
    return np.ones(n_edges, dtype=float) / np.sqrt(float(n_edges))


def orthogonal_projectors(b1: np.ndarray, b2: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact, coexact, and harmonic orthogonal projectors.

    The Moore-Penrose inverse is used because graph Laplacians have a constant
    null direction.  The resulting projectors implement the Euclidean Hodge
    decomposition used in the manuscript.
    """
    n_edges = b1.shape[1]
    p_exact = b1.T @ np.linalg.pinv(b1 @ b1.T, rcond=1.0e-12) @ b1
    if b2.shape[1] == 0:
        p_coexact = np.zeros((n_edges, n_edges), dtype=float)
    else:
        p_coexact = b2 @ np.linalg.pinv(b2.T @ b2, rcond=1.0e-12) @ b2.T
    p_harmonic = np.eye(n_edges) - p_exact - p_coexact
    # Remove round-off asymmetry so all saved projectors are visibly symmetric.
    p_exact = 0.5 * (p_exact + p_exact.T)
    p_coexact = 0.5 * (p_coexact + p_coexact.T)
    p_harmonic = 0.5 * (p_harmonic + p_harmonic.T)
    return p_exact, p_coexact, p_harmonic


def assert_close(value: float, tolerance: float, label: str) -> None:
    """Raise an informative error if an exact structural check is not met."""
    if abs(value) > tolerance:
        raise AssertionError(f"{label}: {value:.3e} exceeds tolerance {tolerance:.3e}")


def solve_case(
    name: str,
    b1: np.ndarray,
    b2: np.ndarray,
    x0: np.ndarray,
    u0: np.ndarray,
    settings: RunSettings,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Integrate one deterministic baseline run and package its numerical data."""
    n_nodes, n_edges = b1.shape
    if x0.shape != (n_nodes,) or u0.shape != (n_edges,):
        raise ValueError("Initial states have incompatible dimensions.")

    l1 = b1.T @ b1 + b2 @ b2.T
    p_exact, p_coexact, p_harmonic = orthogonal_projectors(b1, b2)
    time = np.linspace(0.0, settings.final_time, settings.n_time_points)
    y0 = np.concatenate((x0, u0))

    def rhs(_: float, state: np.ndarray) -> np.ndarray:
        x = state[:n_nodes]
        u = state[n_nodes:]
        return np.concatenate((-b1 @ u, b1.T @ x - settings.beta * (l1 @ u)))

    solution = solve_ivp(
        rhs,
        (0.0, settings.final_time),
        y0,
        method="DOP853",
        t_eval=time,
        rtol=settings.rtol,
        atol=settings.atol,
        max_step=settings.max_step,
    )
    if not solution.success:
        raise RuntimeError(f"{name} simulation failed: {solution.message}")

    x = solution.y[:n_nodes]
    u = solution.y[n_nodes:]
    x_mean = np.mean(x, axis=0)
    disagreement = np.linalg.norm(x - x_mean[None, :], axis=0)
    edge_norm = np.linalg.norm(u, axis=0)
    harmonic_component = p_harmonic @ u
    harmonic_norm = np.linalg.norm(harmonic_component, axis=0)
    energy = 0.5 * (disagreement**2 + edge_norm**2)

    arrays = {
        "time": time,
        "x": x,
        "u": u,
        "b1": b1,
        "b2": b2,
        "l1": l1,
        "p_exact": p_exact,
        "p_coexact": p_coexact,
        "p_harmonic": p_harmonic,
        "x0": x0,
        "u0": u0,
        "opinion_disagreement": disagreement,
        "edge_norm": edge_norm,
        "harmonic_norm": harmonic_norm,
        "energy": energy,
    }
    metadata: dict[str, Any] = {
        "case": name,
        "filled": bool(b2.shape[1]),
        "n_nodes": int(n_nodes),
        "n_edges": int(n_edges),
        "n_faces": int(b2.shape[1]),
        "settings": asdict(settings),
        "equations": "x_dot = -B1 u; u_dot = B1.T x - beta (B1.T B1 + B2 B2.T) u",
        "orientation": "Edges are oriented 0->1->...->11->0; the polygonal face follows that orientation.",
        "solver": "scipy.integrate.solve_ivp(method='DOP853')",
    }
    return arrays, metadata


def diagnostics(
    arrays: dict[str, np.ndarray],
    boundary: np.ndarray,
) -> dict[str, float]:
    """Return concise numerical diagnostics for one run."""
    x = arrays["x"]
    u = arrays["u"]
    energy = arrays["energy"]
    boundary_amplitude = boundary @ u
    mean_values = np.mean(x, axis=0)
    energy_increments = np.diff(energy)
    return {
        "initial_opinion_mean": float(mean_values[0]),
        "terminal_opinion_mean": float(mean_values[-1]),
        "mean_opinion_drift": float(abs(mean_values[-1] - mean_values[0])),
        "initial_edge_norm": float(np.linalg.norm(u[:, 0])),
        "terminal_edge_norm": float(np.linalg.norm(u[:, -1])),
        "initial_harmonic_norm": float(arrays["harmonic_norm"][0]),
        "terminal_harmonic_norm": float(arrays["harmonic_norm"][-1]),
        "terminal_opinion_disagreement": float(arrays["opinion_disagreement"][-1]),
        "initial_boundary_amplitude": float(boundary_amplitude[0]),
        "terminal_boundary_amplitude": float(boundary_amplitude[-1]),
        "largest_energy_increase": float(max(0.0, np.max(energy_increments))),
    }


def validation_report(
    unfilled: dict[str, np.ndarray],
    filled: dict[str, np.ndarray],
    boundary: np.ndarray,
    settings: RunSettings,
) -> dict[str, float | bool | str]:
    """Verify the controlled design, Hodge decomposition, and predicted dynamics."""
    b1_u, b2_u, l1_u = unfilled["b1"], unfilled["b2"], unfilled["l1"]
    b1_f, b2_f, l1_f = filled["b1"], filled["b2"], filled["l1"]
    p_h_u, p_h_f = unfilled["p_harmonic"], filled["p_harmonic"]
    p_c_f = filled["p_coexact"]

    unfilled_boundary_projection_error = float(np.linalg.norm(p_h_u @ boundary - boundary))
    filled_harmonic_projection_norm = float(np.linalg.norm(p_h_f @ boundary))
    filled_coexact_projection_error = float(np.linalg.norm(p_c_f @ boundary - boundary))
    filled_face_eigen_residual = float(
        np.linalg.norm(l1_f @ boundary - settings.n_cycle_nodes * boundary)
    )
    shared_b1_error = float(np.linalg.norm(b1_u - b1_f))
    shared_x0_error = float(np.linalg.norm(unfilled["x0"] - filled["x0"]))
    shared_u0_error = float(np.linalg.norm(unfilled["u0"] - filled["u0"]))
    unfilled_chain_error = float(np.linalg.norm(b1_u @ b2_u))
    filled_chain_error = float(np.linalg.norm(b1_f @ b2_f))
    nonface_laplacian_error = float(np.linalg.norm(l1_u - b1_u.T @ b1_u))
    boundary_exact_orthogonality = float(abs(boundary @ (b1_u.T @ unfilled["x0"])))

    # The boundary coefficient is exactly constant in the unfilled case and
    # exactly amplitude*exp(-beta*n*t) in the filled case, up to ODE error.
    boundary_amp_unfilled = boundary @ unfilled["u"]
    boundary_amp_filled = boundary @ filled["u"]
    expected_filled = settings.circulation_amplitude * np.exp(
        -settings.beta * settings.n_cycle_nodes * filled["time"]
    )
    unfilled_boundary_drift = float(
        np.max(np.abs(boundary_amp_unfilled - settings.circulation_amplitude))
    )
    filled_boundary_solution_error = float(np.max(np.abs(boundary_amp_filled - expected_filled)))

    # Structural checks: any failure indicates that the experiment is not the
    # intended controlled comparison and execution should stop.
    tolerance = 5.0e-11
    assert_close(shared_b1_error, tolerance, "The two B1 matrices differ")
    assert_close(shared_x0_error, tolerance, "The two x0 vectors differ")
    assert_close(shared_u0_error, tolerance, "The two u0 vectors differ")
    assert_close(unfilled_chain_error, tolerance, "Unfilled boundary-of-boundary error")
    assert_close(filled_chain_error, tolerance, "Filled boundary-of-boundary error")
    assert_close(nonface_laplacian_error, tolerance, "Unexpected unfilled face contribution")
    assert_close(unfilled_boundary_projection_error, 1.0e-10, "Boundary is not harmonic when unfilled")
    assert_close(filled_harmonic_projection_norm, 1.0e-10, "Boundary is harmonic when filled")
    assert_close(filled_coexact_projection_error, 1.0e-10, "Boundary is not coexact when filled")
    assert_close(filled_face_eigen_residual, 1.0e-10, "Incorrect filled face eigenvalue")
    assert_close(boundary_exact_orthogonality, 1.0e-10, "Exact and circulation components are not orthogonal")
    assert_close(unfilled_boundary_drift, 5.0e-8, "Unfilled boundary circulation is not conserved")
    assert_close(filled_boundary_solution_error, 5.0e-8, "Filled boundary circulation misses predicted decay")

    return {
        "all_required_checks_passed": True,
        "same_B1_error": shared_b1_error,
        "same_x0_error": shared_x0_error,
        "same_u0_error": shared_u0_error,
        "unfilled_B1_B2_norm": unfilled_chain_error,
        "filled_B1_B2_norm": filled_chain_error,
        "unfilled_boundary_harmonic_projection_error": unfilled_boundary_projection_error,
        "filled_boundary_harmonic_projection_norm": filled_harmonic_projection_norm,
        "filled_boundary_coexact_projection_error": filled_coexact_projection_error,
        "filled_boundary_L1_eigenvalue": float(settings.n_cycle_nodes),
        "filled_boundary_L1_eigen_residual": filled_face_eigen_residual,
        "exact_boundary_orthogonality_error": boundary_exact_orthogonality,
        "unfilled_boundary_conservation_error": unfilled_boundary_drift,
        "filled_boundary_predicted_decay_error": filled_boundary_solution_error,
        "interpretation": (
            "The two simulations use identical B1, x0, and u0.  The added polygonal face "
            "changes the common boundary circulation from harmonic to coexact."
        ),
    }


def save_case(output_dir: Path, arrays: dict[str, np.ndarray], metadata: dict[str, Any]) -> None:
    """Save a compressed data file and readable metadata sidecar for one case."""
    result_dir = output_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    stem = f"figure2_{metadata['case']}"
    np.savez_compressed(result_dir / f"{stem}.npz", **arrays)
    with (result_dir / f"{stem}.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def write_summary(output_dir: Path, rows: list[dict[str, float | str]]) -> None:
    """Write the two run-level diagnostic rows to a CSV file."""
    result_dir = output_dir / "results"
    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / "figure2_controlled_summary.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_figure(
    unfilled: dict[str, np.ndarray],
    filled: dict[str, np.ndarray],
    boundary: np.ndarray,
    settings: RunSettings,
    output_dir: Path,
) -> None:
    """Generate the replacement Figure 2 in PNG and PDF formats.

    The left panel shows full-run edge norms.  The right panel zooms into the
    early decay of the common boundary-circulation coordinate and overlays its
    exact filled-case decay law.
    """
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
    figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.35))

    cases = (
        (unfilled, "unfilled 12-cycle (no face)", "#1b7837"),
        (filled, "filled 12-cycle (one polygonal face)", "#762a83"),
    )
    for arrays, label, color in cases:
        axes[0].plot(arrays["time"], arrays["edge_norm"], color=color, linewidth=2.1, label=label)
        axes[1].plot(
            arrays["time"],
            np.abs(boundary @ arrays["u"]),
            color=color,
            linewidth=2.1,
            label=label,
        )

    prediction = settings.circulation_amplitude * np.exp(
        -settings.beta * settings.n_cycle_nodes * filled["time"]
    )
    axes[1].plot(
        filled["time"],
        prediction,
        color="#252525",
        linestyle="--",
        linewidth=1.4,
        label=r"filled prediction $1.5e^{-0.65\cdot12t}$",
    )

    axes[0].set_title("Full edge-flow norm")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel(r"$\|u(t)\|$")
    axes[0].set_xlim(0.0, settings.final_time)

    axes[1].set_title("Common boundary-circulation amplitude")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel(r"$|\langle c,u(t)\rangle|$")
    axes[1].set_xlim(0.0, min(2.0, settings.final_time))

    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=8.7)

    figure.suptitle("Controlled filling experiment: identical 1-skeleton and initial circulation", y=1.02)
    figure.tight_layout()
    figure.savefig(figure_dir / "fig02_filled_vs_unfilled.png", dpi=300, bbox_inches="tight")
    figure.savefig(figure_dir / "fig02_filled_vs_unfilled.pdf", bbox_inches="tight")
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository directory in which Figure 2 files are written (default: repository root).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a short 12-time-unit installation check instead of the manuscript T=100 run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = RunSettings(final_time=12.0, n_time_points=481) if args.quick else RunSettings()
    output_dir = args.output_dir.resolve()

    b1 = oriented_cycle_incidence(settings.n_cycle_nodes)
    b2_unfilled = face_boundary_matrix(settings.n_cycle_nodes, filled=False)
    b2_filled = face_boundary_matrix(settings.n_cycle_nodes, filled=True)
    x0 = initial_node_state(settings.n_cycle_nodes)
    circulation = boundary_circulation(settings.n_cycle_nodes)
    u0 = b1.T @ x0 + settings.circulation_amplitude * circulation

    unfilled, unfilled_metadata = solve_case(
        "unfilled", b1, b2_unfilled, x0, u0, settings
    )
    filled, filled_metadata = solve_case("filled", b1, b2_filled, x0, u0, settings)
    report = validation_report(unfilled, filled, circulation, settings)

    save_case(output_dir, unfilled, unfilled_metadata)
    save_case(output_dir, filled, filled_metadata)
    with (output_dir / "results" / "figure2_controlled_validation.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(report, handle, indent=2)

    summary_rows: list[dict[str, float | str]] = []
    for case_name, arrays in (("unfilled", unfilled), ("filled", filled)):
        row: dict[str, float | str] = {"case": case_name}
        row.update(diagnostics(arrays, circulation))
        summary_rows.append(row)
    write_summary(output_dir, summary_rows)
    plot_figure(unfilled, filled, circulation, settings, output_dir)

    print("Controlled Figure 2 computation completed.")
    print(f"Output directory: {output_dir}")
    print("Key validation results:")
    print(f"  identical B1 error: {report['same_B1_error']:.3e}")
    print(f"  identical u0 error: {report['same_u0_error']:.3e}")
    print(f"  unfilled harmonic-projection error: {report['unfilled_boundary_harmonic_projection_error']:.3e}")
    print(f"  filled coexact-projection error: {report['filled_boundary_coexact_projection_error']:.3e}")
    print(f"  filled L1 boundary eigenvalue: {report['filled_boundary_L1_eigenvalue']:.0f}")
    print(f"  unfilled circulation conservation error: {report['unfilled_boundary_conservation_error']:.3e}")
    print(f"  filled predicted-decay error: {report['filled_boundary_predicted_decay_error']:.3e}")


if __name__ == "__main__":
    main()
