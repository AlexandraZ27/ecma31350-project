# Heterogeneous Average Marginal Treatment Effects of Immigration: Age, Education and Year

*Internal memo for the project team. Extends the neural panel NPIV estimator in `npiv/neural/full_neural/` (the "current fit") with commune education, following the roadmap in CLAUDE.md. All new results are in `npiv/neural/full_neural_heterogeneity/`; `full_neural/` is unchanged.*

## Summary

We added a resident-education moderator to both neural stages and estimated prespecified heterogeneous average marginal treatment effects (AMTEs) by age, education and year, with a 399-draw commune bootstrap for each of two specifications. Four findings matter most.

First, there is no robust evidence that the immigration slope varies with commune age or education. No age or education contrast is significant after the declared Holm correction, in either specification, and the education contrasts change sign between specifications.

Second, the overall immigration slope is not robust to how education enters the model. With 2008 baseline education (the primary specification), the full-panel AMTE falls from 0.88 / 1.13 / 0.98 in the current fit to 0.38 / 0.25 / 0.03, the five network initializations disagree in sign, and the bootstrap intervals all cover zero. With annual education (the secondary specification), the estimates are 0.73 / 1.17 / −0.09, close to the current fit for crime concerns and preventive behavior, and the preventive-behavior AMTE is significant (p = 0.01). Victimization is near zero in both education specifications.

Third, the most stable result across all three specifications is a rise in the crime-concerns slope between 2008 and 2017 (0.15–0.25, unadjusted p between 0.03 and 0.065). It does not survive the Holm correction in the heterogeneity runs. The large 2017-minus-2008 contrast for preventive behavior in the current fit (1.30) reappears with baseline education (1.22) but disappears with annual education (0.06).

Fourth, the estimator is numerically sound throughout: derivative and quadrature checks pass at about 1e-10, bootstrap identity refits reproduce every target, and the current fit reproduces exactly in the new software environment. The instability is statistical (a weakly pinned-down slope), not computational.

Taken together, the honest summary is that the data cannot distinguish age- or education-dependent immigration effects, and that the headline immigration effect is sensitive to allowing education-specific trends. The diagnostics in Section 7 are designed to explain that sensitivity before anything is written up externally.

## 1. Moderators

### Education crosswalk

The ENUSC education level (`nivel`) changed numbering in 2015. The pooled Stata labels in the replication data are correct only for 2015–2017; read naively, they place 19–24% of pre-2015 respondents in "Prekinder/Kinder" and imply a jump in secondary completion from about 0.3 to 0.6 in 2015. We reconstructed the 2008–2014 coding by matching each old code to the 2015+ level with the same last-grade (`curso`) and completion (`termino`) profile. The matches are close: for example, old code 4 and new code 7 (Media técnico-profesional) both have 67% at fourth grade and 13% at fifth, and old code 10 and new code 11 (Postítulo) both split 44/56 between first and second year. Old code 2 combines básica and primaria, and old codes 7 and 8 both correspond to técnico de nivel superior. `curso` and `termino` show no break at 2015.

The crosswalk is inferred, not taken from the official INE dictionaries, and should be confirmed against them. The measure we use, the share of respondents aged 25+ who completed secondary education or more, does not depend on the uncertain codes (old codes 1, 7 and 8 are unambiguously below secondary or tertiary). Mean years of schooling would depend on them and was not built. Codes 96 and 99 are treated as missing, never as zero schooling; they affect at most 0.3% of rows. The codebook is `moderators/education_codebook.csv` in each specification directory.

### Validation

With the crosswalk, the national share rises smoothly from about 0.555 in 2008 to 0.66–0.67 in 2017 in all three outcome samples. There is no 2015 jump. The one irregularity is 2014, which sits 3–4 points above trend before 2015 falls back. National samples are large enough that this cannot be sampling error, so it reflects survey composition in that wave; the 2011 dip of about 2 points shows that swings of this size occur within a single coding regime. 2014 is also the year with unusually small crime-concern (`pc_19`) cells: the smallest has 11 respondents aged 25+, and all 12 cells with fewer than 30 are in 2014.

### Specifications

| Specification | Role | Age | Education |
|---|---|---|---|
| Current fit (`full_neural/`) | reference | annual mean | not included |
| `baseline_educ` | primary | annual mean | 2008 share, carried to all years |
| `annual_educ` | secondary | annual mean | share in each commune-year |

The structural equation is `Y_mt = alpha_m + b_t + g(A_mt, age_mt, male_share_mt, educ_mt, year) + u_mt`, and education enters the first-stage density as well. Everything else is the current specification: eleven raw 2008 origin shares as instruments, the same tuning grids, folds, seeds and loss criteria, five averaged outcome-network initializations, and equal cell weights over 1,010 commune-years. Age is the contemporaneous mean in both new specifications, as you chose, so the age comparisons are contemporaneous conditional moderation even in the primary specification. Annual education may itself respond to immigration, so the secondary specification conditions on a possibly post-treatment variable.

## 2. Targets and inference

All targets were fixed before any point estimate was inspected and are held fixed in every bootstrap draw (`<outcome>/target_definitions.json`). Every target is the derivative of the fitted response with respect to immigration, `A = log(1 + immigrants per 10,000)`, in outcome points per unit of A, averaged with equal cell weights.

Observed-group targets average the cell derivatives within low, middle and high terciles. For a moderator that is constant within commune, the terciles are taken over the 101 communes; for annual moderators, they are taken within each year. The headline contrast is high minus low. Standardized curves replace only the moderator in a fixed set of supported reference profiles, evaluated at the 10th, 30th, 50th, 70th and 90th percentiles; the curve contrast is 90th minus 10th. The year curve evaluates the same fixed profiles in each year category. Reference profiles must lie inside every comparison bin's marginal 5–95% range and convex hull over all continuous coordinates.

| | Year curve | Age curve | Education curve |
|---|---|---|---|
| Current fit (3 coordinates) | 300 / 266 / 261 | — | — |
| `baseline_educ` | 188 / 155 / 156 | 560 / 526 / 543 | 469 / 487 / 515 |
| `annual_educ` | 179 / 144 / 148 | 555 / 517 / 536 | 403 / 431 / 425 |

Counts are for crime concerns / preventive behavior / victimization. Adding education removes about 40% of the year-curve profiles, so the new year curves average over a different population than the current memo's curve and should be reported alongside it, not as a replacement.

Inference repeats the current memo's procedure: whole commune histories resampled within the original fold strata, both stages refitted, selected architectures and stopping held fixed. P-values are two-sided centered-bootstrap tail probabilities, and intervals are symmetric, from the 380th ordered absolute error. Contrasts are computed within each draw, so they are paired. In addition, we report simultaneous 95% bands from a studentized maximum, and a flat-curve test that asks whether a curve's points differ from their own mean. Holm's correction is applied over the declared headline family: education high-minus-low, age high-minus-low and the common-profile 2017-minus-2008 contrast, for each of three outcomes (nine tests). All other p-values are unadjusted. Inference is conditional on the selected tuning and the fixed evaluation targets.

## 3. Fit diagnostics

| | Current fit | `baseline_educ` | `annual_educ` |
|---|---|---|---|
| First-stage density gain from shares | 0.315 / 0.259 / 0.259 | 0.320 / 0.373 / 0.373 | 0.298 / 0.360 / 0.363 |
| Folds where shares improve the density | 4 / 4 / 4 | 4 / 5 / 5 | 4 / 5 / 5 |
| First-stage mean-prediction R² | .64 / .63 / .63 | .74 / .74 / .74 | .73 / .74 / .74 |
| Outcome stage: held-out MSE gain over FE-only | 0.197 / 0.346 / 0.287 | 0.144 / 0.197 / 0.129 | 0.147 / 0.516 / 0.197 |
| Range of AMTE across five initializations | 0.73–1.02 / 0.86–1.38 / 0.83–1.23 | −0.05–0.73 / −0.34–0.79 / −0.34–0.40 | 0.42–0.93 / 1.06–1.32 / −0.46–0.26 |

The FE-only held-out MSE (14.591 / 6.539 / 15.446) is identical across all three fits, confirming the sample and folds are unchanged. Part of the first-stage R² gain comes from education predicting treatment levels across communes, which commune effects absorb in the outcome stage, so it does not by itself indicate more identifying variation. Every outcome network selects the smallest architecture ([8]) with 50 or 100 training steps.

The outcome stage is where the specifications differ. With baseline education, the held-out improvement over a model with only commune and year effects shrinks by 27–55%. The five initializations reach almost the same training loss (14.58–14.80 for crime concerns) while their average slopes differ in sign. The loss is therefore nearly flat along the direction that determines the immigration slope. With annual education, the preventive-behavior network improves on the current fit (gain 0.516 against 0.346) and its initializations agree closely; crime concerns are intermediate, and victimization remains unstable.

The numerical checks pass everywhere. Analytic derivatives agree with finite differences to about 2–4e-10, quadrature agrees with a 64-node Hermite check to about 1e-10, and the new feature code reproduces the original functions exactly on the original inputs. Bootstrap identity refits reproduce all 112 targets per outcome within the 1e-5 tolerance for both specifications; in the smoke test, densities matched to 1e-15 and targets to 6e-10. Refitting the current model in the new environment (Python 3.14, torch 2.15, against the recorded 3.9.6 and 2.8) reproduces its estimates within 1e-6, so the changes above are caused by adding education, not by the software change.

## 4. Overall immigration effect

| | Current fit | `baseline_educ` | `annual_educ` |
|---|---|---|---|
| Crime concerns | 0.884 (0.338), p = .055 | 0.381 (0.423), p = .43 | 0.728 (0.354), p = .11 |
| Preventive behavior | 1.132 (0.613), p = .088 | 0.245 (0.793), p = .79 | 1.170 (0.338), p = .01 |
| Victimization | 0.980 (0.477), p = .078 | 0.033 (0.510), p = .97 | −0.087 (0.473), p = .88 |

Entries are full-panel AMTE (bootstrap SE), centered-bootstrap p-value. The symmetric 95% intervals are, for the current fit, [−0.02, 1.79] / [−0.48, 2.74] / [−0.12, 2.08]; for `baseline_educ`, [−0.56, 1.32] / [−1.28, 1.77] / [−0.90, 0.97]; and for `annual_educ`, [−0.23, 1.68] / [0.42, 1.91] / [−0.98, 0.81].

Three readings are possible, and the evidence so far does not choose between them.

The first is that the current headline partly attributes education-related trends to immigration. Education and the origin shares are both fixed within commune, and identification comes from shares interacting with year. A network that also sees education can generate education-by-year trends that resemble share-by-year variation. If 2008 education is correlated with the shares, the two compete to explain outcome trends, which would both lower and destabilize the immigration slope. This is the high-income-origin threat from `docs/memo_instruments_controls.md` appearing inside the model.

The second is that the primary specification is simply too weakly identified to say anything, and its low point estimates are noise around a slope that is genuinely poorly determined. The sign-changing initializations and the wide intervals, which contain the current estimates except, narrowly, for victimization, are consistent with this.

The third, relevant to the secondary specification, is that conditioning on annual education is a different estimand. It holds contemporaneous composition fixed, and if immigration changes who lives in a commune, that conditioning can move the estimate in either direction.

Victimization is the clearest case: its AMTE is near zero once education enters in either form, against 0.98 in the current fit. Crime concerns sit between the two education specifications, and preventive behavior survives intact only with annual education.

No formal test of the change between the current fit and the new specifications is available yet, because the heterogeneity bootstraps used seed 20261127 and the current fit's used 20261126, so their resamples differ. The two education specifications did share a seed and fold strata, so their draws are paired; see Section 7.

## 5. Heterogeneity by age and education

| | `baseline_educ` | `annual_educ` |
|---|---|---|
| Age, high minus low tercile | 0.046 (p = .23) / 0.176 (.135) / 0.055 (.42) | 0.024 (.55) / 0.089 (.28) / 0.110 (.060) |
| Age curve, p90 minus p10 | 0.087 (.14) / 0.323 (.083) / 0.073 (.43) | 0.075 (.22) / 0.216 (.15) / 0.144 (.098) |
| Age curve, flat-curve test p | .23 / .15 / .55 | .20 / .11 / .18 |
| Education, high minus low tercile | −0.013 (.74) / −0.023 (.86) / 0.034 (.64) | 0.057 (.25) / 0.105 (.49) / 0.087 (.26) |
| Education curve, p90 minus p10 | −0.038 (.55) / −0.185 (.43) / 0.033 (.67) | 0.149 (.11) / 0.305 (.065) / 0.096 (.30) |
| Education curve, flat-curve test p | .72 / .64 / .92 | .17 / .068 / .41 |

Entries are for crime concerns / preventive behavior / victimization, with centered-bootstrap p-values. The Holm-adjusted p-values for the six headline age and education contrasts are 0.48 or higher in every case.

The age estimates point the same way in both specifications: the immigration slope is somewhat larger in older communes, most visibly for preventive behavior in the primary specification and for victimization in the secondary (p = 0.060). None of these is individually conclusive, and none survives correction. The education estimates are less consistent. With baseline education, the contrasts are near zero or negative and the curves are flat (flat-curve p between 0.64 and 0.92). With annual education, every contrast turns positive and the preventive-behavior curve approaches significance (p = 0.065 for the contrast, 0.068 for the flat-curve test). Because the two specifications answer different questions (predetermined versus contemporaneous composition), and because the annual measure has the 2014 composition swing, we would not report the annual education pattern as a finding without the diagnostics below.

The correct reading is "no detectable heterogeneity," not "no heterogeneity." The intervals are wide; for example, the primary preventive-behavior age contrast is compatible with anything from −0.06 to 0.41.

## 6. Heterogeneity by year

| | Current fit | `baseline_educ` | `annual_educ` |
|---|---|---|---|
| Crime concerns, 2017 minus 2008 | 0.253 (p = .028) | 0.145 (.065) | 0.181 (.053) |
| Preventive behavior, 2017 minus 2008 | 1.303 (.005) | 1.218 (.018) | 0.065 (.81) |
| Victimization, 2017 minus 2008 | −0.023 (.81) | 0.037 (.70) | 0.047 (.53) |
| Flat-curve test p, common profiles | — | .05 / .01 / .74 | .053 / .068 / .39 |
| Flat-curve test p, observed years | — | .068 / .018 / .78 | .055 / .028 / .65 |

The contrasts use each specification's common reference profiles (the current fit's three-coordinate set, the new fits' four-coordinate sets), so the current-fit column is not directly comparable to the others. Holm-adjusted p-values for the 2017-minus-2008 contrasts are 0.52 / 0.16 / 1.00 in the primary specification and 0.47 / 1.00 / 1.00 in the secondary.

The crime-concerns slope rises over the decade in every specification, with similar magnitude and borderline significance; this is the most stable time pattern we have. The preventive-behavior pattern depends on the specification. Its large increase in the current fit and the primary specification disappears with annual education, even though annual education strengthens its overall AMTE. One explanation is that annual education, which rises over time, absorbs part of what the other specifications attribute to year. The primary preventive-behavior curve also has a sharp dip in 2014 (−0.83, between 0.39 in 2013 and 1.01 in 2015). Since primary education is fixed at its 2008 value, that dip cannot come from the annual education swing; it is a feature of the 2014 wave.

The simultaneous bands for the curve levels are about ±1 to ±2 and contain zero almost everywhere, yet the flat-curve and contrast tests detect variation. There is no contradiction: every point on a curve shares the uncertainty in the overall slope level, which cancels when points on the same curve are compared. Report both, so that "every band covers zero" is not read as "no change over time."

## 7. Recommended diagnostics

These are proposed, not yet run. The first three address the sensitivity of the overall effect and should come before any external write-up.

**Paired comparisons between specifications.** The two education specifications used the same bootstrap seed and fold strata, so their draws resample identical communes. Differencing the saved `bootstrap_vectors_<outcome>.npz` files draw by draw gives a paired test of whether baseline and annual education produce different overall AMTEs and time contrasts, at no additional fitting cost; the `commune_draws` field in each draw file should first be checked for identical resamples. A paired comparison with the current fit requires one new bootstrap run of either education specification with seed 20261126 (about 15 minutes). That needs a small edit to make the bootstrap seed a command-line option.

**Education and the identifying variation.** Regress `educ_sec_2008` on the eleven 2008 shares across the 101 communes, and measure how much of the share-by-year variation that identifies the model, after removing commune and year effects, is explained by education-by-year terms. A strong relationship supports the first reading in Section 4; a weak one points to the second.

**Cell-level comparison of slopes.** Compare the saved cell derivatives (`cells_primary.csv::marginal_effect`) across the three fits by education tercile and year. This shows whether the drop with baseline education is uniform or concentrated, for instance in 2014 or among high-education communes.

**Initialization sensitivity.** Refit the primary point estimate with 20 rather than 5 outcome-network initializations, holding the selected architecture and stopping fixed. This shows whether the ensemble average is stable once optimization noise is reduced. It is a diagnostic, not a replacement for the prespecified estimate.

**Alternative baseline education measure.** Repeat the primary specification with CASEN 2006 household-head years of schooling (`x_c06_years_educ`, available for all 101 communes) in place of the 2008 ENUSC share. A one-cell 2008 ENUSC value is noisy, whereas CASEN is pre-treatment, needs no crosswalk and measures a different population. Agreement would make the collapse less likely to be measurement-driven.

**Is annual education a post-treatment variable?** Check whether the shares-by-year first stage predicts annual education beyond commune and year effects. If it does, the secondary specification conditions on an outcome of immigration and should be presented as conditional moderation only.

**Support of the annual education curve.** Count cells by year within each annual education quintile. The support screen did not use year, so low education values may be evaluated on late-year profiles where they are rare.

**The 2014 wave.** Re-estimate the year targets with 2014 cells excluded from the averaging (not from the fit), and document the 2014 sample design from INE materials. 2014 combines small crime-concern cells, the education composition swing and the preventive-behavior dip.

**Housekeeping.** Confirm the crosswalk against the INE dictionaries for 2008–2014, extend `verify_full_neural.py` to rebuild the new fits independently, and add raw-rate or percentage-change versions of the headline targets if those units are wanted (apply the chain rule cell by cell before averaging, as CLAUDE.md describes).

## 8. Limitations

Inference is a conditional commune-bootstrap approximation: it holds tuning, group cutoffs, curve grids and reference profiles fixed, assumes communes are independent conditional on common time shocks, and has no theorem behind it for early-stopped neural NPIV derivatives. It is not robust to weak instruments, and the primary specification's flat loss surface suggests weak identification of the slope is a real concern. A good first-stage density fit does not establish instrument validity or completeness. Age and education comparisons describe how the immigration slope varies with those characteristics; they are not effects of changing a commune's age or schooling. Annual moderators may be affected by immigration. The education crosswalk is inferred rather than documented. Failing to reject zero is not evidence that immigration has no effect or that effects are homogeneous.

## 9. Files and commands

All paths are relative to the repository root.

| Path | Contents |
|---|---|
| `npiv/neural/heterogeneity/education.py` | crosswalk, codebook, commune-year education moderators |
| `npiv/neural/heterogeneity/features.py` | named-feature replacements for the hard-coded input slices, with an equivalence check |
| `npiv/neural/heterogeneity/targets.py` | target definitions, support screens, inference functions |
| `npiv/neural/heterogeneity/run_heterogeneity.py` | point fit for either specification |
| `npiv/neural/heterogeneity/bootstrap_heterogeneity.py` | commune bootstrap saving the full target vector per draw |
| `npiv/neural/audit_heterogeneity_moderators.py` | read-only moderator audit |
| `npiv/neural/full_neural_heterogeneity/<spec>/` | fits: `results.json`, `moderators/`, `<outcome>/cells_primary.csv`, `target_definitions.json`, `targets_point.csv`, `feature_manifest.json` |
| `npiv/neural/full_neural_heterogeneity/<spec>/inference/` | `heterogeneity_inference.csv`, `headline_contrasts.csv`, `joint_curve_tests.json`, `bootstrap_vectors_<outcome>.npz`, draws |

```sh
.venv/bin/python npiv/neural/heterogeneity/run_heterogeneity.py --spec baseline_educ        # or annual_educ
.venv/bin/python npiv/neural/heterogeneity/bootstrap_heterogeneity.py --spec baseline_educ --replicates 399 --workers 4
.venv/bin/python npiv/neural/heterogeneity/bootstrap_heterogeneity.py --spec baseline_educ --summarize-only --replicates 399
```

Each point fit took about 16 minutes and each bootstrap about 13–15 minutes on the project MacBook Air with four workers. Remove `full_neural_heterogeneity/baseline_educ_quick/` (the smoke test) before committing; keep `rep_data/` excluded.
