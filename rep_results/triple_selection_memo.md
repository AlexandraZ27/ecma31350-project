# Triple-selection Lasso IV: what was selected, and what it implies

*Cross-section extension of Ajzenman, Dominguez & Undurraga (2023), Tables VI–IX. 28 November 2026.*
*Script: `rep_scripts/triple_selection_iv.py`. Full output: `rep_results/triple_selection_output.txt`, `triple_selection_results.csv`, `triple_selection_selected.csv` (merged in PR #1).*

## Bottom line

- **Replication anchor holds.** The paper specification (Bartik instrument, age and hombre) reproduces Tables VI–IX exactly: 18.61 (6.79) for crime as a top concern, first-stage F = 17.35.
- **The crime-concern effect survives data-driven selection, at a smaller size.** For the concern index (`pc_19`), the main specification gives 9.81 (4.13), against 13.58 (5.32) in the paper. Its wild-cluster Anderson–Rubin p-value is 0.021; under the same test the paper's own estimate has p = 0.10.
- **The preventive-behavior effect weakens.** `pc_20` is 8.52 (3.36) in the main specification with a wild-cluster p of 0.077, and p = 0.12–0.20 with the broad and 2002 share sets.
- **Victimization stays insignificant with HC0 SEs everywhere,** but the region-robust test rejects in the broad and 2002 share sets. The apparent victimization effects disappear once each outcome's own 2008 level is dropped from the controls.
- **Identification moves away from Peru.** Lasso selects the Argentina and Germany shares, which predict *lower* immigration growth. The first stage is weak (F ≈ 5–9 in the main specification). Estimates are sensitive to the penalty level and to whether each outcome's 2008 baseline level is controlled for.

---

## 1. Candidate sets

All variables come from `dataset_construction/build_datasets.py`, run unchanged on the openICPSR replication package. The build matched the reference: Check 1 exact, Check 4 = 18.61 (6.79), and `docs/` unchanged. Nothing was constructed for this analysis beyond what the build produces. Names and definitions are in `docs/variable_groups.json` and `docs/data_dictionary.csv`.

**Outcomes and treatment.**
- The 20 outcomes of Tables VI–IX, as 2017 − 2008 changes, ×100.
- Endogenous variable: `deltaimm`, the paper's 2008–2017 change in log immigrants per capita.
- Robustness endogenous variable: `d_lnrate_stock_imm`, which uses an all-foreign-born 2002 base.

### Instruments

| Set | Variables | Count | Construction |
|---|---|---|---|
| `bartik` | `deltaimm_instr` | 1 | The paper's shift-share: $\sum_n \theta_{nm,2008}\,\Delta\ln MIGR_n$ (UN growth of nationality *n* outside Chile) |
| `paper11_2008` | `sh08p_*` | 11 | The paper's 2008 shares (13-country 2002 census base + cumulative 2005–08 permits) |
| `expanded_2008_primary` | `sh08_*` | 35 | 2008 shares of every nationality (2002 census of all foreign-born + 2005–08 permits). Tier: ≥ 500 immigrants in 2008 and present in ≥ 25 sample municipalities |
| `expanded_2008_broad` | `sh08_*` | 68 | Same construction, tier ≥ 50 immigrants and ≥ 10 municipalities |
| `expanded_2002_primary` | `sh02_*` | 35 | 2002 census-only shares, primary tier |

When shares are used as separate instruments, the shifts play no role: each share's shift is a constant, so it only rescales that instrument.

### Controls: `pretreatment_pool` (98 candidates)

| Group | Prefix | Count | Content |
|---|---|---|---|
| CASEN 2006 household heads | `x_c06_` | 7 | Age, share male, income per capita (level and log), schooling, years of education, native post-18 education |
| CASEN 2003, 2000 | `x_c03_`, `x_c00_` | 4 + 4 | Age, share male, income per capita, plus a missing indicator for each wave |
| 2002 census immigrants | `x_imm02_` | 6 | Foreign-born rate (level and log); shares university-educated, low-educated, young, female |
| Baseline immigration | `x_lnrate_imm08*`, `x_imm_flow_rate2008` | 4 | 2008 log stock per 10k (all permits, permanent residence, visas); 2008 permit flow |
| ENUSC 2008 outcome levels | `x_y08_` | 20 | 2008 level of each outcome |
| ENUSC 2008 respondents | `x_resp08_` | 3 | Share male, mean age, share employed |
| ENUSC pre-period levels | `x_pre03_`, `x_pre05_`, `x_pre06_` | 16 each | 2003/2005/2006 levels of 15 outcomes, plus a missing indicator |
| Other | `x_dist08_mean_distance`, `x_ln_pop` | 2 | Mean genetic distance of 2008 immigrants to Chileans; log population |

**Excluded:** `x_radio_pc`, which is measured in 2019.

**Missing values (memo rule).**
- The 15 `x_pre03_` levels are missing for 24 of 101 municipalities, so they were dropped.
- 36 variables (the CASEN 2003/2000 means and the ENUSC 2005/2006 levels) were mean-imputed, with their missing indicators kept.
- That leaves **83 candidates**. In the age + hombre specification it is 81, because the `x_c06_age` and `x_c06_hombre` duplicates are dropped.

## 2. Procedure

The union-of-selections triple selection of the memo (§3), following Chernozhukov, Hansen and Spindler (2015):

1. Lasso of `deltaimm` on (shares, pool), giving selected shares and controls $X_1$. Form the post-Lasso fitted value $\hat d$. For the single Bartik index, the index is kept unpenalized and only controls are selected.
2. Lasso of each outcome on the pool, giving $X_2$.
3. Lasso of $\hat d$ on the pool, giving $X_3$.
4. Unpenalized 2SLS on $X_1 \cup X_2 \cup X_3$, instrumenting with the selected shares.

**Penalty:** BCCH plug-in with heteroskedastic loadings, using the `hdm::rlasso` defaults (c = 1.1, γ = 0.1/log n).

**Inference:**
- HC0 SEs with normal p-values (as `ivreg2, robust`).
- Anderson–Rubin (AR) test and confidence set.
- AR test cluster-robust by region, with a wild cluster bootstrap p-value (Webb weights, 15 regions). This is the preferred test, since it is robust to both weak instruments and few clusters.
- Hansen J.
- The CHS partialling-out estimator as a check.

## 3. What was selected

### Instruments

| Specification | Selected shares | First-stage F* |
|---|---|---|
| Paper | Bartik index (no selection) | 17.35 |
| Bartik, controls selected | Bartik index | 9.27 |
| `paper11_2008` | Argentina | 3.35 |
| **`expanded_2008_primary` (main)** | **Argentina, Germany** | **6.69** |
| Primary, age + hombre forced | Argentina, Germany | 7.57 |
| `expanded_2008_broad` | Argentina, Germany | 6.66 |
| `expanded_2002_primary` | Argentina, Germany, Sweden (2002 shares) | 10.20 |
| Primary, 0.5 × plug-in λ | Argentina, China, Germany, UK, Sweden, Taiwan | 4.05 |
| Primary, 2 × plug-in λ | none: no estimate reported | – |

\*Robust (HC1) F, shown for `del_problema3`. It varies slightly across outcomes because the step-2 controls differ.

**Why Argentina and Germany, not Peru.** Both shares enter the first stage with a negative sign: municipalities with large established Argentine or German communities in 2008 saw smaller immigration growth.

| 2008 share | Mean | First-stage t (share alone) | Corr. with log income 2006 | Corr. with 2008 immigration level | Corr. with university share of 2002 immigrants |
|---|---|---|---|---|---|
| Argentina | 24.5% | −5.67 | −0.31 | −0.54 | −0.33 |
| Germany | 1.7% | −5.33 | 0.14 | −0.19 | 0.39 |
| Peru | 28.7% | 3.99 | 0.17 | 0.66 | −0.13 |

Peru, which dominates the paper's Bartik index (correlation with it 0.91), is only the third-strongest single predictor. It is not selected once Argentina is in, because the two are strongly negatively correlated (−0.71).

The source of identification therefore changes:
- **Paper:** places with Peruvian networks received more immigrants.
- **Here:** places with Argentine and European communities received fewer.

Germany is one of the high-income origins the group memo flags as a possible proxy for affluent municipalities. Its share correlates positively with income and with the university share of earlier immigrants.

### Controls in the main specification

**Outcome-independent (the same for all 20 outcomes):**
- **Step 1 (d on Z, X):**
  - `x_c03_ypc`: CASEN 2003 income per capita
  - `x_imm02_rate`: 2002 foreign-born per 10k
  - `x_imm02_young_sh`: share of 2002 immigrants classified young
  - `x_y08_vict_hurto`: 2008 theft victimization
- **Step 3 ($\hat d$ on X):**
  - `x_imm02_lnrate`, `x_imm02_young_sh`
  - `x_y08_del_problema3`: 2008 share naming crime a top concern
  - `x_y08_vict_hurto`
  - `x_pre05_vict_roboviolent`: 2005 violent robbery
  - `x_pre06_vict_roboviv`: 2006 burglary
  - `x_dist08_mean_distance`: ethnic distance of 2008 immigrants

**Outcome-specific (step 2):**
- Usually just the outcome's own 2008 level. It is selected for **17 of 20 outcomes in every specification**.
- Some outcomes also pick up `x_c03_missing` or `x_pre05_vict_roboviolent`.
- The housing and neighborhood-security indices also pick up `x_c06_ypc`, `x_imm02_lowed_sh` and `x_lnrate_imm08`.
- In total, 9–14 controls per outcome. The full lists are in `triple_selection_selected.csv`.

**Most frequently selected** across the seven plug-in-λ specifications × 20 outcomes (140 cases):

| Variable | Times selected |
|---|---|
| `x_pre05_vict_roboviolent` | 38 |
| `x_y08_vict_hurto` | 28 |
| `x_c03_missing` | 28 |
| `x_y08_del_problema3` | 19 |
| `x_y08_del_tend_barrio` | 16 |
| `x_imm02_lowed_sh` | 15 |
| `x_c06_ypc`, `x_y08_vict_robovehi`, `x_lnrate_imm08`, `x_y08_Index_Vivienda` | 14 each |

**Controls the memo flagged as key confounders are mostly not selected:**
- Baseline immigration (`x_lnrate_imm08`) enters only for two indices, through step 2.
- Log income (`x_c06_ln_ypc`) is selected once.
- The university share of 2002 immigrants (`x_imm02_univ_sh`) is never selected.

This matters because one of the selected instruments, Germany, is exactly the kind of share those controls were meant to address.

## 4. Results

Coefficient (HC0 SE) [wild-cluster AR p]. Outcomes ×100; coefficients are percentage points per unit change in log immigration.

| Outcome | Paper | Bartik + selected controls | Main (35 shares) |
|---|---|---|---|
| **Table VI: crime concerns** | | | |
| Crime top-2 problem | 18.61 (6.79) [0.054] | 13.44 (5.43) [0.017] | 7.31 (3.33) [0.224] |
| Crime affects personal life | 14.94 (7.00) [0.190] | 21.42 (6.80) [0.023] | 11.83 (4.89) [0.090] |
| Crime affects quality of life | 16.07 (6.67) [0.077] | 24.41 (10.73) [0.022] | 13.84 (7.83) [0.081] |
| Feels unsafe | 4.79 (6.49) [0.616] | 0.08 (7.73) [0.987] | −9.92 (6.20) [0.129] |
| Expects to be a victim | 16.91 (8.92) [0.010] | 16.75 (7.30) [0.029] | 16.16 (6.64) [0.102] |
| **Concern index (`pc_19`)** | **13.58 (5.32) [0.104]** | **13.98 (5.40) [0.045]** | **9.81 (4.13) [0.021]** |
| **Table VII: crime trends** | | | |
| Rising in neighborhood | 13.44 (8.27) [0.232] | 28.85 (9.39) [0.005] | 19.04 (7.97) [0.126] |
| Rising in municipality | 8.74 (8.65) [0.401] | 5.98 (6.18) [0.520] | 0.34 (6.24) [0.895] |
| Rising in country | 1.71 (4.82) [0.508] | 1.05 (4.71) [0.641] | 1.23 (4.56) [0.773] |
| **Table VIII: preventive behavior** | | | |
| Home security index | 10.03 (4.70) [0.026] | 10.03 (4.26) [0.003] | 6.71 (3.07) [0.042] |
| Neighbor security index | 12.44 (4.06) [0.002] | 7.08 (5.56) [0.243] | 10.31 (3.99) [0.067] |
| Owns a weapon | 0.92 (1.62) [0.456] | −1.84 (1.15) [0.080] | −1.06 (1.05) [0.616] |
| **Preventive index (`pc_20`)** | **11.44 (4.04) [0.011]** | **11.04 (5.79) [0.005]** | **8.52 (3.36) [0.077]** |
| **Table IX: victimization** | | | |
| Theft | 0.32 (3.56) [0.933] | 2.11 (2.72) [0.326] | 0.77 (2.30) [0.811] |
| Robbery by surprise | −0.60 (2.95) [0.913] | 6.84 (2.41) [0.030] | 2.61 (1.39) [0.026] |
| Vehicle theft | −0.95 (0.71) [0.081] | 0.70 (0.42) [0.022] | 0.57 (0.43) [0.272] |
| Burglary | 1.13 (1.83) [0.500] | −0.59 (1.83) [0.791] | −2.19 (1.56) [0.016] |
| Assault | 1.87 (1.59) [0.133] | 0.30 (0.85) [0.574] | −0.57 (0.64) [0.415] |
| Violent robbery | 3.09 (2.10) [0.256] | 10.25 (4.47) [0.032] | 5.96 (2.64) [0.082] |
| **Any victimization (`vict_agreg`)** | **3.50 (5.21) [0.745]** | **10.77 (6.15) [0.111]** | **5.09 (4.23) [0.064]** |

### Across instrument sets (summary indices)

| | Paper | Main | Age + hombre forced | Broad (68) | 2002 shares | Alt. endogenous |
|---|---|---|---|---|---|---|
| Concern index | 13.58 [0.104] | 9.81 [0.021] | 10.03 [0.075] | 9.03 [0.047] | 9.37 [0.063] | 5.22 [0.349] |
| Preventive index | 11.44 [0.011] | 8.52 [0.077] | 6.43 [0.121] | 6.70 [0.130] | 5.51 [0.204] | 4.36 [0.453] |
| Any victimization | 3.50 [0.745] | 5.09 [0.064] | 2.39 [0.250] | 5.23 [0.001] | 6.04 [0.024] | 1.07 [0.585] |

The paper's 11 shares, data-weighted, give weaker and imprecise estimates: concern index 6.11 (5.42), first-stage F = 3.4. At 0.5 × λ the concern index falls to 2.64 (2.55). At 2 × λ no share survives.

## 5. Caveats

1. **Weak first stages.** Across outcomes, the median first-stage F is:
   - about 7 in the main specification (range 5–9)
   - 4 with the paper's 11 shares
   - 13 with the 2002 shares and with Bartik plus selected controls

   The paper's is 17. HC0 t-tests are unreliable at this strength, so treat the AR and wild-cluster AR p-values as the headline inference.

2. **Validity of the selected shares is untested.** Argentina and Germany carry the identification, but the paper's pre-trend evidence and Rotemberg argument are about Peru. The group memo's §2 diagnostics have not yet been run for these two shares: a balance table and pre-trends.

3. **Each outcome's own 2008 level is usually selected, and it matters.** In the main specification, dropping it changes:
   - crime top-2 problem from 7.31 to 17.87
   - robbery by surprise from 2.61 to −4.72
   - any victimization from 5.09 to −0.92

   Part of its predictive power is mechanical: the 2008 sampling error enters the 2017 − 2008 change with the opposite sign. Every estimate without it is in the output file.

4. **The penalty level matters a lot.**
   - At 0.5 × λ, 20–35 controls are selected per outcome, which the memo would call fragile at n = 101.
   - At 2 × λ, no instrument is selected.

5. **The partialling-out check disagrees.** For the main specification, the CHS orthogonal estimator gives 4.39 for the concern index and 0.63 for the preventive index, against 9.81 and 8.52 from post-Lasso 2SLS. The memo expects these to be close.

6. **`x_c03_missing` is a dummy for a single municipality** (Hualpén, which is absent from CASEN 2003). Selecting it, which happens in 28 cases, effectively removes Hualpén from the estimation. It also made the textbook Hansen J weighting matrix singular. The script now computes J after partialling out the controls, and checks confirm it has the right size.

7. **Few clusters.** With 15 regions, region-clustered SEs are unreliable, so the wild cluster bootstrap is used instead. Under it, even the paper's own concern-index estimate is only marginal (p = 0.10).

8. **Overidentification.** With the three 2002 shares, the AR confidence set is empty for 8 of 20 outcomes, and J rejects at 5% for several. No single β is consistent with all three shares, which points to either invalid shares or heterogeneous effects.

## 6. Suggested next steps

1. Run the memo's balance table and pre-trend tests for the Argentina and Germany shares, and compare them with Peru's.
2. Decide on single-municipality indicators such as `x_c03_missing`: drop them from the pool, or keep them and report the result.
3. Pre-register whether the outcome's 2008 level is allowed. A natural alternative is the pre-2008 levels (`x_pre06_`), which avoid the mechanical correlation.
4. As a robustness check, force in the memo's flagged confounders (`x_lnrate_imm08`, `x_c06_ln_ypc`, `x_imm02_univ_sh`).
5. Report the wild-cluster AR p-values and AR sets as the headline inference.

## Reproduce

From the repository root:

```bash
python -I dataset_construction/build_datasets.py --rep-root <path to Replication>
python -I rep_scripts/triple_selection_iv.py data rep_results     # ~10 s
python -I rep_scripts/triple_selection_iv.py --selftest           # simulated-data checks
```

Requires numpy, pandas, scipy, scikit-learn and pyarrow.
