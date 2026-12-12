# Heterogeneous Effects of Immigration on Crime Perceptions

This ECMA31350 project extends Ajzenman, Dominguez, and Undurraga (2023), *Immigration, Crime, and Crime (Mis)Perceptions*. It studies whether immigration affects crime concerns, preventive behavior, and victimization in 101 Chilean municipalities, and whether those effects vary with age, education, and year.

The final paper combines two analyses: neural nonparametric instrumental variables (NPIV) on the 2008–2017 commune-year panel, and triple-selection post-Lasso IV on changes between 2008 and 2017. The reported NPIV treatment effects use annual education in both stages. The triple-selection analysis selects nationality-share instruments and pre-treatment controls, with weak-instrument-robust inference and sensitivity checks.

The manuscript is [paper/final_paper.tex](paper/final_paper.tex), and the compiled paper is [paper/aux/final_paper.pdf](paper/aux/final_paper.pdf). Tables are written into the LaTeX source; the analysis scripts produce supporting CSV/JSON files rather than automatically replacing those tables.

## Directory layout

| Path | Contents |
| --- | --- |
| `paper/` | Final manuscript, disclosure, consolidated bibliography, and the three figure PDFs. `paper/aux/` contains the current PDFs and LaTeX build files. |
| `dataset_construction/` | Dataset builder and the municipality-code check reported in Appendix A. |
| `rep_scripts/` | Original-paper replication, triple-selection IV, AMSE robustness, linear first-stage diagnostics, and figure generation. |
| `rep_results/` | Saved results used in the paper and appendices. |
| `npiv/neural/` | Shared neural estimation code, fixed sample/fold definitions, and retained NPIV results. |
| `npiv/neural/full_neural_heterogeneity/annual_educ/` | Final NPIV fits, education moderators, target definitions, and 399 bootstrap draws per outcome. |
| `npiv/neural/full_neural_heterogeneity/audit/` | Education-code and moderator audits supporting the panel construction. |
| `npiv/neural/full_neural/` | Earlier treatment-density fits and held-out diagnostics used by Appendix C, plus their provenance. Unused treatment-effect outputs have been archived. |
| `docs/` | Data dictionary, variable groups, nationality tiers, and input/cleanup inventories. |
| `miscellaneous/` | Original dataset-build log and municipality-code check output. |
| `rep_data/Replication/` | Available source-data files read by the retained scripts, plus the original package README. These data are excluded from Git. |
| `data/` | Derived cross-section and panel datasets produced by the builder; excluded from Git and currently absent. |
| `archive/` | Local archive of unused scripts/results, paper fragments, old memos and slides, reference PDFs, stale builds, and unused replication-package files. Paths mirror their original locations. The entire directory is excluded from Git. |

The first-stage diagnostic table in Appendix C is based on the earlier `full_neural/` run, which uses age, male share, and year as controls. This is why its density artifacts remain active. Table 1 and Figure 1 instead use `full_neural_heterogeneity/annual_educ/`. These are distinct saved analyses; neither has been recomputed or substituted during cleanup.

## Results-to-code map

| Final-paper material | Scripts | Saved source |
| --- | --- | --- |
| Table 1: overall AMTEs, subgroup/percentile contrasts, and time contrasts | `heterogeneity/run_heterogeneity.py`, `heterogeneity/bootstrap_heterogeneity.py` under `npiv/neural/` | `annual_educ/inference/heterogeneity_inference.csv`, `headline_contrasts.csv`, `joint_curve_tests.json`; initialization ranges are in `annual_educ/results.json` |
| Figure 1: age, education, and time curves with simultaneous bands | `rep_scripts/plot_heterogeneity_curves.py` | The same annual-education inference files and each outcome's `target_definitions.json` |
| Section 2.3.2: Kleibergen–Paap first-stage statistic, 2.57 | `rep_scripts/npiv_first_stage_annual.py` | `rep_results/npiv_first_stage_annual/pc_19/weak_instrument_diagnostic.json` |
| Table C.1: held-out NPIV and OLS first-stage performance | `npiv/neural/run_full_neural.py`, `rep_scripts/compare_npiv_tsls_first_stage.py` | `npiv/neural/full_neural/<outcome>/first_stage_diagnostics.json`; `rep_results/npiv_first_stage_comparison/diagnostics.json` |
| Tables 2–3 and D.3–D.6: triple-selection estimates, sensitivity, selected variables, and all outcomes | `rep_scripts/triple_selection_iv.py` | `rep_results/triple_selection_results.csv`, `triple_selection_selected.csv`, `triple_selection_output.txt`; instrument descriptives also use the constructed cross-section |
| Table E.1 and AMSE sensitivity discussion | `rep_scripts/triple_selection_amse.py` | `rep_results/triple_selection_amse_results.csv`, `triple_selection_amse_output.txt` |
| Appendix A and Tables D.1–D.2: data and candidate sets | `dataset_construction/build_datasets.py`, `check_marga_marga.py`, `npiv/neural/audit_heterogeneity_moderators.py` | `docs/data_dictionary.csv`, `variable_groups.json`, `nationality_tiers.csv`, `miscellaneous/`, and the moderator audit |
| Original-paper replication comparisons | `rep_scripts/replicate.py`; the paper specification in `triple_selection_iv.py` | `rep_results/replication_output.txt` and the triple-selection results |

Outcome identifiers are `pc_19` (crime concerns), `pc_20` (preventive behavior), and `vict_agreg` (victimization). Each has 1,010 equally weighted commune-year cells in the NPIV analysis.

## What each retained script does

### Data construction and linear IV

| Script | Purpose |
| --- | --- |
| `dataset_construction/build_datasets.py` | Builds the 101-municipality cross-section and commune-year panel from the replication inputs. Reconstructs nationality shares, creates candidate controls, checks replication, and writes datasets plus the dictionary, groups, tiers, and build log. Writes Stata files even when optional Parquet support is unavailable. |
| `dataset_construction/check_marga_marga.py` | Reconstructs immigration shares for Quilpué, Limache, and Villa Alemana to check the census/permit municipality-code mismatch discussed in Appendix A. Prints its findings. |
| `rep_scripts/replicate.py` | Replicates the original paper's Tables I–IV and VI–IX using fixed-effects OLS and 2SLS; writes `replication_output.txt`. |
| `rep_scripts/triple_selection_iv.py` | Performs triple-selection Lasso and post-selection 2SLS across the candidate sets. Reports selected variables, HC0 uncertainty, first-stage diagnostics, Anderson–Rubin tests and wild-cluster bootstrap p-values, Hansen tests, and sensitivity to penalties, controls, and the orthogonal estimator. |
| `rep_scripts/triple_selection_amse.py` | Implements the Appendix E robustness exercise choosing instrument dictionaries and first-stage penalties by approximate mean squared error. Imports the triple-selection script's shared estimation and data-loading functions. |
| `rep_scripts/compare_npiv_tsls_first_stage.py` | Reconstructs OLS first-stage predictions using exactly the saved NPIV cells and commune folds, checks the saved NPIV scores, and writes the comparison used in Table C.1. Requires no neural retraining. |
| `rep_scripts/npiv_first_stage_annual.py` | Builds annual age/education interactions with immigration and computes the commune-clustered Kleibergen–Paap rank Wald statistic reported in Section 2.3.2. |
| `rep_scripts/npiv_first_stage.py` | Supplies `kp_wald_f` and its numerical validation to the annual diagnostic. Retained as an imported dependency; its standalone baseline-moderator results are archived. |
| `rep_scripts/panel_first_stage.py` | Supplies helpers imported by `npiv_first_stage.py`. Its older respondent-weighted standalone experiment is superseded; its results are archived. The file remains to preserve the import chain without changing numerical code. |

### Neural NPIV and figures

| Script | Purpose |
| --- | --- |
| `npiv/neural/panel.py` | Loads and aggregates the original respondent panel, checks the instrument/sample construction, creates commune folds, absorbs fixed effects, and serializes results. |
| `npiv/neural/outcome_network.py` | Defines the tanh response network, input scaling, integrated response helpers, and analytic treatment derivatives. |
| `npiv/neural/run_full_neural.py` | Shared Gaussian-mixture density and response-training engine, including tuning, integration, and numerical checks. Imported by the education extension; also generated the earlier density diagnostics retained for Appendix C. |
| `npiv/neural/mixture_quadrature.py` | Constructs short Gaussian quadrature rules for fitted mixture densities, used when refitting the bootstrap models. |
| `npiv/neural/audit_heterogeneity_moderators.py` | Audits education codes, completion status, missingness, cell counts, age variation, and CASEN education coverage. Does not fit outcome models. |
| `npiv/neural/heterogeneity/education.py` | Harmonizes ENUSC education codes and builds outcome-specific commune-year shares completing secondary education or more among respondents aged 25+. |
| `npiv/neural/heterogeneity/features.py` | Adds named covariates to both neural stages while reusing the shared estimation engine; checks equivalence with the original feature construction. |
| `npiv/neural/heterogeneity/targets.py` | Defines fixed percentile cutoffs, supported reference profiles, group AMTEs, standardized curves, paired contrasts, scalar bootstrap inference, simultaneous bands, and Holm adjustments. |
| `npiv/neural/heterogeneity/run_heterogeneity.py` | Tunes and fits both stages with education, saves models and target definitions, computes point estimates, and checks analytic derivatives and target aggregation. Use `--spec annual_educ` for the final paper. |
| `npiv/neural/heterogeneity/bootstrap_heterogeneity.py` | Resamples complete commune histories within the original folds, refits both stages, and summarizes all targets and paired contrasts. Can rebuild inference from saved draws without refitting. Use `--spec annual_educ`. |
| `rep_scripts/plot_heterogeneity_curves.py` | Reads the saved annual-education estimates and simultaneous bands and produces `paper/figures/heterogeneity_age.pdf`, `heterogeneity_education.pdf`, and `heterogeneity_time.pdf`. The manuscript stacks them into one three-row figure. |

## Inputs and environment

Download the original replication package from [openICPSR, project 161061, version 1](https://www.openicpsr.org/openicpsr/project/161061/version/V1/view) and place the required files under `rep_data/Replication/`. [docs/input_inventory.json](docs/input_inventory.json) lists the input paths checked during cleanup and records which were already missing.

At cleanup on December 12, 2026, the saved results and the individual-level NPIV source `rep_data/Replication/data/analysis/IV_panel.dta` were present. However, `data/cross_section.parquet` and `data/cross_section.dta` were absent, as were the required builder inputs `data/raw/immigration_Correciones.dta` and `data/raw/cod_com.dta` inside the replication package. The optional `data/raw/countTS.dta` was also absent. Restore those inputs from the original package before rebuilding the cross-section and rerunning triple selection. They were not removed by this cleanup.

Run commands from the repository root unless otherwise indicated. One way to create a Python environment is:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` lists dependencies for the retained scripts; it is not a lock file. `pyarrow` is optional because the dataset builder also writes `.dta` files. The historical `npiv/neural/requirements-neural.txt` records the older neural environment, not the annual-education fit's environment. The latter records Python 3.14.8, PyTorch 2.15.0, and NumPy 2.5.5 in its `results.json`; the earlier diagnostic run records PyTorch 2.8.0 and NumPy 2.0.2. Consult those manifests when attempting numerical reproduction across machines.

## Reproduction commands

### Build the paper and regenerate its figures

```sh
python rep_scripts/plot_heterogeneity_curves.py
cd paper
latexmk -lualatex -synctex=1 -interaction=nonstopmode -halt-on-error final_paper.tex
```

The PDF is written to `paper/aux/final_paper.pdf`, as required by the VS Code workflow. The build needs LuaLaTeX, Biber, and the shared course style `adenc.sty`. That style is outside this repository, expected at `../../../adenc.sty` relative to the repository root (`../../../../adenc.sty` from `paper/`). The source and figures are otherwise self-contained in `paper/`; archived fragments are not included.

### Rebuild summaries from saved results

```sh
python rep_scripts/compare_npiv_tsls_first_stage.py
python npiv/neural/heterogeneity/bootstrap_heterogeneity.py --spec annual_educ --summarize-only --replicates 399
```

These commands use retained artifacts and do not train new models. The bootstrap runner checks the saved code/model/target compatibility hashes. Its historical CLI default is `baseline_educ`, so explicitly pass `--spec annual_educ` as above.

### Rebuild datasets and the linear IV analysis

After restoring the missing inputs:

```sh
python dataset_construction/build_datasets.py
python dataset_construction/check_marga_marga.py
python rep_scripts/replicate.py rep_data/Replication/data/analysis rep_results
python rep_scripts/triple_selection_iv.py data rep_results
python rep_scripts/triple_selection_amse.py data rep_results
```

The builder writes `data/cross_section.{dta,parquet}` and `data/panel.{dta,parquet}` when Parquet support is installed, along with the metadata in `docs/`. The neural estimator reads the original individual-level `IV_panel.dta` directly rather than using the builder's generic panel file. The AMSE runner additionally writes a candidate-level CSV on a new run; that file was not present among the saved final artifacts.

The annual linear first-stage diagnostic can be reproduced separately:

```sh
python rep_scripts/npiv_first_stage_annual.py --outcome pc_19
```

### Refit the annual-education NPIV analysis

These commands write a separate rerun under `/tmp`, preserving the published fits and draws:

```sh
python npiv/neural/run_full_neural.py --check-only --output /tmp/ecma31350-neural-preflight
python npiv/neural/heterogeneity/run_heterogeneity.py --spec annual_educ --output /tmp/ecma31350-annual-rerun
python npiv/neural/heterogeneity/bootstrap_heterogeneity.py --spec annual_educ --source /tmp/ecma31350-annual-rerun --replicates 399 --workers 4
```

Full tuning and 399 bootstrap refits per outcome are computationally intensive. The saved final run already contains the models, moderator definitions, bootstrap draws, and inference needed to inspect or plot the paper's results. The figure script reads the published `annual_educ/` directory, not the separate rerun directory.

## Archive and preservation

Archived materials remain locally under `archive/`, which is excluded from Git and is not included in a fresh clone. The local `archive/README.md` and `archive/move_manifest.json` document the material and exact moves. Files were moved, not deleted locally; their former tracked locations are removed from the current repository. Retained estimation scripts, source data, model artifacts, reported results, and the manuscript were not edited during the cleanup. Raw replication data remain excluded from Git.
