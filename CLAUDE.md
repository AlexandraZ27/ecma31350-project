# Project guidance

Read [README.md](README.md) for the current project layout, script descriptions, result provenance, missing inputs, and reproduction commands.

- The final manuscript is `paper/final_paper.tex`; build from `paper/` so its PDF goes to `paper/aux/`.
- Final NPIV treatment effects use `npiv/neural/full_neural_heterogeneity/annual_educ/`. Pass `--spec annual_educ` explicitly to the heterogeneity runners.
- The first-stage diagnostic table (Table 1) still uses the earlier density diagnostics in `npiv/neural/full_neural/`; preserve those inputs.
- Preserve numerical scripts and saved artifacts: bootstrap compatibility checks use their hashes.
- `archive/` contains local historical work and is excluded from Git. It is not a source of active analysis instructions. The earlier project memory is preserved locally at `archive/CLAUDE.md`.
- Raw replication data and generated `data/` files are excluded from Git. Their archived counterparts must also remain excluded.
