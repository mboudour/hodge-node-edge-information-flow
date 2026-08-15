#!/usr/bin/env python3
"""Reproducible numerical experiments for the manuscript revision.

This script implements the cochain system

    x_dot = - B1 q
    q_dot = B1.T x - beta L1 q - alpha q - sigma tanh(q / scale),

where L1 = B1.T B1 + B2 B2.T.  Set sigma=0 to omit the bounded nonlinear
term, alpha=0 to omit linear damping, and beta=0 to omit Hodge dissipation.

The implemented experiment suite covers the requested revision comparisons:
  * zero versus nonzero harmonic initialization;
  * unfilled versus filled cycles;
  * complexes with different first-Betti numbers; and
  * baseline, linearly damped, and nonlinear-saturation variants.

The script stores complete trajectories, numerical metadata, a summary CSV,
and publication-ready PNG/PDF figures.  All graph/complex construction,
initial conditions, parameters, solver settings, and random seeds are fixed
inside this file and exported as metadata for reproducibility.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class CellComplex:
    """Finite oriented 2-dimensional cell complex using triangular 2-cells."""

    name: str
    n_nodes: int
    edges: tuple[tuple[int, int], ...]
    triangles: tuple[tuple[int, int, int], ...] = ()

    def incidence_matrices(self) -> tuple[np.ndarray, np.ndarray]:
        """Return B1 (node-edge) and B2 (edge-triangle) incidence matrices."""
        m = len(self.edges)
        t = len(self.triangles)
        b1 = np.zeros((self.n_nodes, m), dtype=float)
        edge_lookup: dict[frozenset[int], tuple[int, tuple[int, int]]] = {}

        for j, (tail, head) in enumerate(self.edges):
            if tail == head:
                raise ValueError("Self-loops are not supported in this experiment suite.")
            key = frozenset((tail, head))
            if key in edge_lookup:
                raise ValueError("Each unoriented edge may occur only once.")
            edge_lookup[key] = (j, (tail, head))
            b1[tail, j] = -1.0
            b1[head, j] = 1.0

        b2 = np.zeros((m, t), dtype=float)
        for k, (a, b, c) in enumerate(self.triangles):
            # Oriented boundary: (a,b) + (b,c) + (c,a).
            for u, v in ((a, b), (b, c), (c, a)):
                key = frozenset((u, v))
                if key not in edge_lookup:
                    raise ValueError(
                        f"Triangle {(a, b, c)} requires missing edge {(u, v)}."
                    )
                j, stored_orientation = edge_lookup[key]
                b2[j, k] = 1.0 if stored_orientation == (u, v) else -1.0

        return b1, b2


@dataclass(frozen=True)
class Experiment:
    """One deterministic simulation specification."""

    name: str
    complex_name: str
    beta: float = 0.65
    alpha: float = 0.0
    sigma: float = 0.0
    scale: float = 1.0
    harmonic_amplitude: float = 0.0
    final_time: float = 100.0
    n_time_points: int = 901


def cycle_complex(n_nodes: int, name: str) -> CellComplex:
    """Unfilled cycle with first Betti number one."""
    edges = tuple((i, (i + 1) % n_nodes) for i in range(n_nodes))
    return CellComplex(name=name, n_nodes=n_nodes, edges=edges)


def path_complex(n_nodes: int, name: str) -> CellComplex:
    """Tree used as a first-Betti-number-zero comparison."""
    return CellComplex(
        name=name,
        n_nodes=n_nodes,
        edges=tuple((i, i + 1) for i in range(n_nodes - 1)),
    )


def filled_disk_complex(n_boundary_nodes: int, name: str) -> CellComplex:
    """Triangulated disk whose boundary is a cycle but whose H1 is zero."""
    center = n_boundary_nodes
    boundary_edges = [(i, (i + 1) % n_boundary_nodes) for i in range(n_boundary_nodes)]
    radial_edges = [(i, center) for i in range(n_boundary_nodes)]
    triangles = tuple((i, (i + 1) % n_boundary_nodes, center) for i in range(n_boundary_nodes))
    return CellComplex(
        name=name,
        n_nodes=n_boundary_nodes + 1,
        edges=tuple(boundary_edges + radial_edges),
        triangles=triangles,
    )


def bouquet_of_cycles(number_of_cycles: int, cycle_length: int, name: str) -> CellComplex:
    """Wedge of unfilled cycles sharing node zero; its first Betti number is the cycle count."""
    if number_of_cycles < 1:
        raise ValueError("A bouquet must contain at least one cycle.")
    if cycle_length < 3:
        raise ValueError("Each cycle must have at least three edges.")

    edges: list[tuple[int, int]] = []
    next_node = 1
    for _ in range(number_of_cycles):
        cycle_nodes = [0] + list(range(next_node, next_node + cycle_length - 1))
        next_node += cycle_length - 1
        edges.extend((cycle_nodes[j], cycle_nodes[j + 1]) for j in range(cycle_length - 1))
        edges.append((cycle_nodes[-1], 0))
    return CellComplex(name=name, n_nodes=next_node, edges=tuple(edges))


def hodge_data(complex_: CellComplex) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Return B1, B2, L1, the harmonic projector, and dim ker(L1).

    The projector is invariant under rotations or sign changes of an
    eigensolver's basis for a repeated zero eigenvalue.  It is therefore used
    in the output and initialization rather than a platform-dependent basis.
    """
    b1, b2 = complex_.incidence_matrices()
    l1 = b1.T @ b1 + b2 @ b2.T
    eigenvalues, eigenvectors = np.linalg.eigh(l1)
    tolerance = 1e-10 * max(1.0, float(np.max(np.abs(eigenvalues))))
    harmonic_basis = eigenvectors[:, eigenvalues <= tolerance]
    harmonic_projector = harmonic_basis @ harmonic_basis.T
    return b1, b2, l1, harmonic_projector, int(harmonic_basis.shape[1])


def initial_opinions(n_nodes: int) -> np.ndarray:
    """Deterministic nonconstant, zero-mean initial opinion vector."""
    indices = np.arange(n_nodes, dtype=float)
    x0 = np.cos(2.0 * np.pi * indices / max(n_nodes, 2)) + 0.35 * np.sin(
        4.0 * np.pi * indices / max(n_nodes, 2)
    )
    return x0 - np.mean(x0)


def canonical_harmonic_direction(harmonic_projector: np.ndarray) -> np.ndarray:
    """Return a deterministic unit vector in the harmonic subspace.

    A sequence of fixed coordinate vectors is projected onto the harmonic
    subspace.  The first nonzero projection is normalized.  This construction
    is independent of arbitrary rotations or sign choices within a degenerate
    eigenspace and is therefore cross-platform reproducible.
    """
    n_edges = harmonic_projector.shape[0]
    tolerance = 1e-12
    seed_vectors = [
        np.ones(n_edges, dtype=float),
        np.arange(1.0, n_edges + 1.0),
        *[np.eye(n_edges, dtype=float)[:, j] for j in range(n_edges)],
    ]
    for seed in seed_vectors:
        candidate = harmonic_projector @ seed
        candidate_norm = np.linalg.norm(candidate)
        if candidate_norm > tolerance:
            return candidate / candidate_norm
    return np.zeros(n_edges, dtype=float)


def initial_edge_flow(
    b1: np.ndarray, harmonic_projector: np.ndarray, x0: np.ndarray, amplitude: float
) -> np.ndarray:
    """Use a gradient component plus an optional canonical harmonic component."""
    q0 = b1.T @ x0
    if amplitude != 0.0:
        q0 = q0 + amplitude * canonical_harmonic_direction(harmonic_projector)
    return q0


def simulate(complex_: CellComplex, spec: Experiment) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Integrate the cochain system and return trajectory arrays and metadata."""
    b1, b2, l1, harmonic_projector, first_betti_number = hodge_data(complex_)
    n_nodes, n_edges = b1.shape
    x0 = initial_opinions(n_nodes)
    q0 = initial_edge_flow(b1, harmonic_projector, x0, spec.harmonic_amplitude)
    y0 = np.concatenate((x0, q0))

    def rhs(_: float, state: np.ndarray) -> np.ndarray:
        x = state[:n_nodes]
        q = state[n_nodes:]
        nonlinear_term = spec.sigma * np.tanh(q / spec.scale) if spec.sigma else 0.0
        x_dot = -b1 @ q
        q_dot = b1.T @ x - spec.beta * (l1 @ q) - spec.alpha * q - nonlinear_term
        return np.concatenate((x_dot, q_dot))

    time_grid = np.linspace(0.0, spec.final_time, spec.n_time_points)
    solution = solve_ivp(
        rhs,
        (0.0, spec.final_time),
        y0,
        method="DOP853",
        t_eval=time_grid,
        rtol=1e-9,
        atol=1e-11,
        max_step=0.10,
    )
    if not solution.success:
        raise RuntimeError(f"Simulation failed for {spec.name}: {solution.message}")

    x = solution.y[:n_nodes]
    q = solution.y[n_nodes:]
    harmonic_component = harmonic_projector @ q
    energy = 0.5 * (np.sum(x * x, axis=0) + np.sum(q * q, axis=0))

    arrays = {
        "time": solution.t,
        "x": x,
        "q": q,
        "harmonic_component": harmonic_component,
        "harmonic_projector": harmonic_projector,
        "energy": energy,
        "b1": b1,
        "b2": b2,
        "l1": l1,
    }
    metadata: dict[str, object] = {
        "experiment": asdict(spec),
        "complex": {
            "name": complex_.name,
            "n_nodes": complex_.n_nodes,
            "edges": [list(edge) for edge in complex_.edges],
            "triangles": [list(triangle) for triangle in complex_.triangles],
        },
        "model": {
            "equations": "x_dot = -B1 q; q_dot = B1.T x - beta L1 q - alpha q - sigma tanh(q/scale)",
            "l1": "L1 = B1.T B1 + B2 B2.T",
            "edge_orientation": "Each stored edge (tail, head) is oriented tail -> head.",
            "solver": "scipy.integrate.solve_ivp(method='DOP853', rtol=1e-9, atol=1e-11, max_step=0.10)",
        },
        "topology": {
            "first_betti_number": first_betti_number,
            "boundary_of_boundary_norm": float(np.linalg.norm(b1 @ b2)),
        },
    }
    return arrays, metadata


def metrics(arrays: dict[str, np.ndarray], metadata: dict[str, object]) -> dict[str, float | int | str]:
    """Create numerical diagnostics for the reproducibility summary."""
    x = arrays["x"]
    q = arrays["q"]
    energy = arrays["energy"]
    harmonic_component = arrays["harmonic_component"]
    opinion_disagreement = np.linalg.norm(x - np.mean(x, axis=0, keepdims=True), axis=0)
    harmonic_norm = np.linalg.norm(harmonic_component, axis=0)
    return {
        "experiment": str(metadata["experiment"]["name"]),
        "complex": str(metadata["complex"]["name"]),
        "first_betti_number": int(metadata["topology"]["first_betti_number"]),
        "final_opinion_disagreement": float(opinion_disagreement[-1]),
        "final_edge_norm": float(np.linalg.norm(q[:, -1])),
        "final_harmonic_norm": float(harmonic_norm[-1]),
        "initial_harmonic_norm": float(harmonic_norm[0]),
        "mean_opinion_drift": float(abs(np.mean(x[:, -1]) - np.mean(x[:, 0]))),
        "largest_energy_increase": float(np.max(np.diff(energy))),
        "boundary_of_boundary_norm": float(metadata["topology"]["boundary_of_boundary_norm"]),
    }


def save_case(
    output_root: Path, spec: Experiment, arrays: dict[str, np.ndarray], metadata: dict[str, object]
) -> None:
    """Save all numerical state and a human-readable metadata sidecar."""
    data_dir = output_root / "results" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_dir / f"{spec.name}.npz", **arrays)
    with (data_dir / f"{spec.name}.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def diagnostics(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = arrays["x"]
    q = arrays["q"]
    opinion_disagreement = np.linalg.norm(x - np.mean(x, axis=0, keepdims=True), axis=0)
    edge_norm = np.linalg.norm(q, axis=0)
    harmonic_component = arrays["harmonic_component"]
    harmonic_norm = np.linalg.norm(harmonic_component, axis=0)
    return arrays["time"], opinion_disagreement, edge_norm, harmonic_norm


def save_figure(figure: plt.Figure, output_root: Path, stem: str) -> None:
    figure_dir = output_root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(figure_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    figure.savefig(figure_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_harmonic_initialization(cases: dict[str, tuple[dict[str, np.ndarray], dict[str, object]]], output_root: Path) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(7.2, 8.2), sharex=True)
    for name, label, color in (
        ("zero_harmonic_initialization", "zero harmonic initialization", "#1f77b4"),
        ("nonzero_harmonic_initialization", "nonzero harmonic initialization", "#d62728"),
    ):
        arrays, _ = cases[name]
        time, disagreement, edge_norm, harmonic_norm = diagnostics(arrays)
        axes[0].plot(time, disagreement, label=label, color=color, linewidth=2.0)
        axes[1].plot(time, edge_norm, label=label, color=color, linewidth=2.0)
        axes[2].plot(time, harmonic_norm, label=label, color=color, linewidth=2.0)
    axes[0].set_ylabel("opinion disagreement")
    axes[1].set_ylabel("edge-flow norm")
    axes[2].set_ylabel("harmonic-flow norm")
    axes[2].set_xlabel("time")
    axes[0].set_title("Harmonic initialization controls persistent edge circulation")
    axes[0].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.25)
    save_figure(figure, output_root, "fig01_harmonic_initialization")


def plot_filled_unfilled(cases: dict[str, tuple[dict[str, np.ndarray], dict[str, object]]], output_root: Path) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(7.2, 6.0), sharex=True)
    for name, label, color in (
        ("unfilled_cycle", "unfilled cycle (H1 nontrivial)", "#2ca02c"),
        ("filled_disk", "filled disk (H1 trivial)", "#9467bd"),
    ):
        arrays, _ = cases[name]
        time, disagreement, edge_norm, harmonic_norm = diagnostics(arrays)
        axes[0].plot(time, edge_norm, label=label, color=color, linewidth=2.0)
        axes[1].plot(time, harmonic_norm, label=label, color=color, linewidth=2.0)
    axes[0].set_ylabel("edge-flow norm")
    axes[1].set_ylabel("harmonic-flow norm")
    axes[1].set_xlabel("time")
    axes[0].set_title("Filled and unfilled cycles have different harmonic capacity")
    axes[0].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.25)
    save_figure(figure, output_root, "fig02_filled_vs_unfilled")


def plot_cycle_rank(cases: dict[str, tuple[dict[str, np.ndarray], dict[str, object]]], output_root: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    names = (
        "rank_0_path",
        "rank_1_bouquet",
        "rank_2_bouquet",
        "rank_3_bouquet",
    )
    colors = ("#7f7f7f", "#1f77b4", "#ff7f0e", "#d62728")
    for name, color in zip(names, colors):
        arrays, metadata = cases[name]
        time, disagreement, edge_norm, harmonic_norm = diagnostics(arrays)
        h1_dimension = metadata["topology"]["first_betti_number"]
        axes[0].plot(time, edge_norm, color=color, linewidth=2.0, label=f"dim H1 = {h1_dimension}")
        axes[1].plot(time, harmonic_norm, color=color, linewidth=2.0, label=f"dim H1 = {h1_dimension}")
    axes[0].set_title("Edge-flow norm")
    axes[1].set_title("Harmonic-flow norm")
    axes[0].set_ylabel("norm")
    for axis in axes:
        axis.set_xlabel("time")
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
    save_figure(figure, output_root, "fig03_varying_cycle_rank")


def plot_variants(cases: dict[str, tuple[dict[str, np.ndarray], dict[str, object]]], output_root: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), sharex=True)
    for name, label, color in (
        ("baseline_variant", "baseline", "#1f77b4"),
        ("linear_damping_variant", "linear damping", "#d62728"),
        ("nonlinear_saturation_variant", "bounded nonlinear saturation", "#2ca02c"),
    ):
        arrays, _ = cases[name]
        time, disagreement, edge_norm, harmonic_norm = diagnostics(arrays)
        axes[0].plot(time, edge_norm, label=label, color=color, linewidth=2.0)
        axes[1].plot(time, harmonic_norm, label=label, color=color, linewidth=2.0)
    axes[0].set_title("Edge-flow norm")
    axes[1].set_title("Harmonic-flow norm")
    axes[0].set_ylabel("norm")
    for axis in axes:
        axis.set_xlabel("time")
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
    save_figure(figure, output_root, "fig04_damping_and_saturation_variants")


def make_experiments(quick: bool) -> tuple[dict[str, CellComplex], list[Experiment]]:
    """Construct the fixed experiment suite used in the revised numerical section."""
    final_time = 24.0 if quick else 100.0
    n_time_points = 481 if quick else 2001
    complexes = {
        "unfilled_cycle": cycle_complex(12, "unfilled_12_cycle"),
        "filled_disk": filled_disk_complex(12, "filled_12_disk"),
        "rank_0_path": path_complex(13, "path_rank_0"),
        "rank_1_bouquet": bouquet_of_cycles(1, 8, "bouquet_rank_1"),
        "rank_2_bouquet": bouquet_of_cycles(2, 8, "bouquet_rank_2"),
        "rank_3_bouquet": bouquet_of_cycles(3, 8, "bouquet_rank_3"),
    }
    common = {"final_time": final_time, "n_time_points": n_time_points}
    experiments = [
        Experiment("zero_harmonic_initialization", "unfilled_cycle", harmonic_amplitude=0.0, **common),
        Experiment("nonzero_harmonic_initialization", "unfilled_cycle", harmonic_amplitude=1.5, **common),
        Experiment("unfilled_cycle", "unfilled_cycle", harmonic_amplitude=1.5, **common),
        Experiment("filled_disk", "filled_disk", harmonic_amplitude=0.0, **common),
        Experiment("rank_0_path", "rank_0_path", beta=3.0, harmonic_amplitude=0.0, **common),
        Experiment("rank_1_bouquet", "rank_1_bouquet", beta=3.0, harmonic_amplitude=1.0, **common),
        Experiment("rank_2_bouquet", "rank_2_bouquet", beta=3.0, harmonic_amplitude=1.0, **common),
        Experiment("rank_3_bouquet", "rank_3_bouquet", beta=3.0, harmonic_amplitude=1.0, **common),
        Experiment("baseline_variant", "unfilled_cycle", harmonic_amplitude=1.5, **common),
        Experiment("linear_damping_variant", "unfilled_cycle", alpha=0.20, harmonic_amplitude=1.5, **common),
        Experiment(
            "nonlinear_saturation_variant",
            "unfilled_cycle",
            sigma=0.30,
            scale=0.75,
            harmonic_amplitude=1.5,
            **common,
        ),
    ]
    return complexes, experiments


def write_summary(output_root: Path, rows: Iterable[dict[str, float | int | str]]) -> None:
    summary_path = output_root / "results" / "summary_metrics.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Directory in which figures and numerical output are written.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use a shorter time horizon for a rapid installation check.",
    )
    args = parser.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
    complexes, experiments = make_experiments(args.quick)
    cases: dict[str, tuple[dict[str, np.ndarray], dict[str, object]]] = {}
    summary_rows: list[dict[str, float | int | str]] = []

    for spec in experiments:
        arrays, metadata = simulate(complexes[spec.complex_name], spec)
        save_case(args.output_root, spec, arrays, metadata)
        cases[spec.name] = (arrays, metadata)
        summary_rows.append(metrics(arrays, metadata))
        print(f"Completed {spec.name}")

    write_summary(args.output_root, summary_rows)
    plot_harmonic_initialization(cases, args.output_root)
    plot_filled_unfilled(cases, args.output_root)
    plot_cycle_rank(cases, args.output_root)
    plot_variants(cases, args.output_root)
    print(f"Results written to: {args.output_root}")


if __name__ == "__main__":
    main()
