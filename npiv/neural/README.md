# Neural NPIV supporting the final paper

See the [project README](../../README.md) for all script descriptions, environment information, and reproduction commands.

- `full_neural_heterogeneity/annual_educ/` contains the final paper's point estimates, fitted networks, fixed targets, and 399 bootstrap draws per outcome. Annual education enters both stages.
- `full_neural_heterogeneity/audit/` contains the education and moderator audits.
- `full_neural/` retains the earlier density fits and held-out diagnostics used by Table 1 in the main paper. Its obsolete treatment-effect inference and memo outputs are archived.
- `reference_design.json` and `reference_profiles/` retain the fixed sample, commune folds, and profiles required by the shared estimator.
- `panel.py`, `outcome_network.py`, `run_full_neural.py`, and `mixture_quadrature.py` are shared estimation dependencies; the education extension lives in `heterogeneity/`.

For the paper's specification, always pass `--spec annual_educ` to `run_heterogeneity.py` and `bootstrap_heterogeneity.py`. Their historical default remains `baseline_educ`; numerical scripts were left unchanged to preserve saved-run hashes.

`requirements-neural.txt` records the older environment. The annual-education run's environment is recorded separately in `full_neural_heterogeneity/annual_educ/results.json`; see the root README before choosing dependencies for a refit.

The previous neural README is preserved locally at `archive/npiv/neural/README.md` relative to the repository root. The archive is excluded from Git.
