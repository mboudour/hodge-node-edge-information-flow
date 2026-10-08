# Numerical outputs

The repository versions deterministic numerical outputs together with the scripts that regenerate them.

- `data/` contains the compressed trajectories and JSON metadata for Figures 1, 3, and 4.
- `summary_metrics.csv` summarizes the Figure 1, 3, and 4 runs.
- `figure2_unfilled.npz` and `figure2_unfilled.json` contain the controlled unfilled Figure 2 run.
- `figure2_filled.npz` and `figure2_filled.json` contain the controlled filled Figure 2 run.
- `figure2_controlled_summary.csv` contains terminal diagnostics for the two controlled Figure 2 runs.
- `figure2_controlled_validation.json` records the required same-`B1`, same-`x0`, same-`u0`, Hodge-projection, chain-complex, and predicted-decay checks.

The Figure 2 outputs supersede the former triangulated-disk comparison. Regenerate all files by following the commands in the repository `README.md`.
