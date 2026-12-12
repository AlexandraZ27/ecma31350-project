"""First stages only: paper panel controls/FE, separate shares, baseline moderators.

Run from the repository root: python3 rep_scripts/panel_first_stage.py
Requires numpy, pandas, scipy, matplotlib, threadpoolctl. No second stage is fitted.

The computation preserves respondent-level OLS exactly. Weighted cell means plus
two within-cell control-moment rows per commune reproduce all cross-products and
commune-cluster scores; this is NOT a regression on equally weighted cell means.
See validation.json for an independent check against respondent-level OLS.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import warnings

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/ecma-first-stage-mpl")
import numpy as np
import pandas as pd
from scipy import linalg, stats
from threadpoolctl import threadpool_limits

# NumPy 2 / macOS Accelerate can leave spurious floating-point status flags.
# Finiteness assertions below remain active for every fitted matrix.
warnings.filterwarnings("ignore", message=r"(divide by zero|overflow|invalid value) encountered in matmul", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
COUNTRIES = "hai per col ven bol arg ecu eeuu esp chi bra".split()
SHARES = ["share2008_" + c for c in COUNTRIES]
TERMS = ["immigration", "immigration_x_time", "immigration_x_age2008",
         "immigration_x_education2008"]
YEARS = list(range(2009, 2018))
SOURCE_URL = ("https://www.ine.gob.cl/docs/default-source/seguridad-ciudadana/"
              "formularios/2008/cuestionario-v-enusc-2008.pdf?sfvrsn=a60ccf07_2")


def save_json(path, obj):
    def convert(x):
        if isinstance(x, dict):
            return {str(k): convert(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [convert(v) for v in x]
        if isinstance(x, np.ndarray):
            return convert(x.tolist())
        if isinstance(x, np.generic):
            return convert(x.item())
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x
    path.write_text(json.dumps(convert(obj), indent=2, allow_nan=False) + "\n")


def baseline_moderators(d, out):
    b = d.loc[d.year.eq(2008)].copy()
    levels = {0: "Never attended", 1: "Preschool", 2: "Basic or primary",
              3: "General secondary", 4: "Technical/professional secondary",
              5: "Humanidades (old secondary)", 6: "Normal (teacher training)",
              7: "Technical training centre", 8: "Professional institute",
              9: "University", 10: "Post-title", 11: "Masters", 12: "Doctorate"}
    # The original questionnaire (page 2), NOT the appended 2017 value labels.
    secondary = pd.Series(np.nan, index=b.index)
    secondary.loc[b.nivel.isin([0, 1, 2])] = 0.0
    sec = b.nivel.isin([3, 4, 5, 6]) & b.termino.isin([1, 2])
    secondary.loc[sec] = b.loc[sec, "termino"].eq(1).astype(float)
    secondary.loc[b.nivel.between(7, 12)] = 1.0
    b["secondary_completed"] = secondary.where(b.edad.ge(25))
    m = b.groupby("cod_com", observed=True).agg(
        age2008=("edad", "mean"), age_count=("edad", "count"),
        education2008=("secondary_completed", "mean"),
        education_valid_count=("secondary_completed", "count"),
        education_age_eligible_count=("edad", lambda a: a.ge(25).sum()))
    m["education2008"] *= 100
    assert len(m) == 101 and m.notna().all().all()
    m["education_missing_count"] = m.education_age_eligible_count - m.education_valid_count
    centers = {"age_years": float(m.age2008.mean()),
               "education_percentage_points": float(m.education2008.mean()),
               "year": 2012.5}
    m["age_centered_per10"] = (m.age2008 - centers["age_years"]) / 10
    m["education_centered_per10pp"] = (m.education2008 - centers["education_percentage_points"]) / 10
    m.to_csv(out / "baseline_moderators.csv")
    pd.DataFrame([{"nivel_2008": k, "label_2008": v,
                   "rule": "0" if k <= 2 else "termino == 1" if k <= 6 else "1",
                   "baseline_respondents": int(b.nivel.eq(k).sum())}
                  for k, v in levels.items()]).to_csv(out / "education_crosswalk.csv", index=False)
    return m, centers


def demean_cells(a, n, group):
    sums = np.zeros((group.max() + 1, a.shape[1]))
    np.add.at(sums, group, a * n[:, None])
    counts = np.bincount(group, weights=n)
    return a - (sums / counts[:, None])[group]


def compress(d, moderators):
    """Exact respondent moments after absorbing commune fixed effects."""
    d = d.sort_values(["cod_com", "year"]).reset_index(drop=True)
    grouped = d.groupby(["cod_com", "year"], observed=True, sort=True)
    idx = grouped.ngroup().to_numpy()
    c = grouped[["edad", "ismale", "lnrate_stock_imm", "imm_instr"] + SHARES].mean().reset_index()
    c = c.merge(moderators, on="cod_com", validate="many_to_one", sort=False)
    assert len(c) == 1010 and grouped.lnrate_stock_imm.nunique().max() == 1
    n = grouped.size().to_numpy(float)
    codes, group = np.unique(c.cod_com, return_inverse=True)
    T = (c.year.to_numpy()[:, None] == np.array(YEARS)[None, :]).astype(float)
    C = c[["edad", "ismale"]].to_numpy(float)
    C[:, 0] /= 10
    A = c.lnrate_stock_imm.to_numpy(float)
    D = np.column_stack([A, A * (c.year.to_numpy() - 2012.5),
                         A * c.age_centered_per10, A * c.education_centered_per10pp])
    Z = np.column_stack([c[s].to_numpy(float) * T[:, j]
                         for s in SHARES for j in range(9)])
    znames = [f"{s}_x_{year}" for s in SHARES for year in YEARS]
    raw = np.column_stack([C, T, D, Z, c.imm_instr])
    within = demean_cells(raw, n, group)
    rows = within * np.sqrt(n)[:, None]

    # All first-stage targets and excluded instruments are constant in each cell.
    # Only respondent age/gender have additional within-cell variation.
    rc = d[["edad", "ismale"]].to_numpy(float)
    rc[:, 0] /= 10
    rc -= C[idx]
    moments = np.zeros((len(codes), 2, 2))
    np.add.at(moments, group[idx], rc[:, :, None] * rc[:, None, :])
    extras = np.zeros((2 * len(codes), rows.shape[1]))
    for j, s in enumerate(moments):
        vals, vecs = linalg.eigh(s)
        assert vals.min() > -1e-7
        extras[2*j:2*j+2, :2] = np.sqrt(np.maximum(vals, 0))[:, None] * vecs.T
    rows = np.vstack([rows, extras])
    clusters = np.r_[c.cod_com.to_numpy(), np.repeat(codes, 2)]
    shares_within = demean_cells(c[SHARES].to_numpy(float), n, group)
    assert np.max(np.abs(shares_within)) < 1e-7
    return {"W": rows[:, :11], "D": rows[:, 11:15], "Z": rows[:, 15:-1],
            "B": rows[:, -1:], "clusters": clusters, "cells": c, "n": n,
            "znames": znames, "respondents": len(d), "raw_shares_within_rank": 0}


def fit_ols(W, Z, Y):
    """Scale by training columns only; least squares handles redundant columns."""
    X = np.column_stack([W, Z])
    scales = np.linalg.norm(X, axis=0)
    scales[scales < 1e-12] = 1
    coef, _, rank, _ = linalg.lstsq(X / scales, Y, lapack_driver="gelsd")
    coef /= scales[:, None]
    assert np.isfinite(coef).all()
    return coef, X @ coef, int(rank)


def cluster_cov(Q, residual, clusters):
    _, group = np.unique(clusters, return_inverse=True)
    scores = np.zeros((group.max() + 1, Q.shape[1]))
    np.add.at(scores, group, Q * residual[:, None])
    return scores.T @ scores  # CR0, as the paper's ivreg2 without 'small'.


def diagnostics(p, sample):
    W, Z, D = (p[x] for x in ["W", "Z", "D"])
    Qw = linalg.qr(W, mode="economic")[0]
    assert np.linalg.matrix_rank(W) == W.shape[1]
    Dr = D - Qw @ (Qw.T @ D)
    Zr = Z - Qw @ (Qw.T @ Z)
    Zscale = np.linalg.norm(Zr, axis=0)
    U, s, _ = linalg.svd(Zr / Zscale, full_matrices=False)
    rank = int((s > s[0] * 1e-10).sum())
    Qz = U[:, :rank]
    Pi = Qz.T @ Dr
    fitted = Qz @ Pi
    resid = Dr - fitted
    xx, hh = Dr.T @ Dr, fitted.T @ fitted
    first_rank = int(np.linalg.matrix_rank(Pi))
    shea = np.diag(linalg.inv(xx)) / np.diag(linalg.inv(hh)) if first_rank == 4 else np.zeros(4)
    canonical = linalg.eigvalsh(hh, xx)
    coef, fullfitted, fullrank = fit_ols(W, Z, D)
    assert np.max(np.abs(fullfitted - (D - resid))) < 1e-7
    table = []
    for j, term in enumerate(TERMS):
        cov = cluster_cov(Qz, resid[:, j], p["clusters"])
        covrank = np.linalg.matrix_rank(cov)
        wald = float(Pi[:, j] @ linalg.solve(cov, Pi[:, j], assume_a="sym")) if covrank == rank else np.nan
        table.append({"sample": sample, "term": term, "respondents": p["respondents"],
                      "communes": 101, "cells": len(p["cells"]), "excluded_instruments": rank,
                      "within_r2": 1 - resid[:, j] @ resid[:, j] / (D[:, j] @ D[:, j]),
                      "partial_r2": 1 - resid[:, j] @ resid[:, j] / (Dr[:, j] @ Dr[:, j]),
                      "shea_partial_r2": shea[j], "cluster_wald_chi2": wald,
                      "cluster_wald_df": rank, "cluster_wald_over_df": wald / rank,
                      "cluster_wald_p": stats.chi2.sf(wald, rank),
                      "cluster_covariance_rank": int(covrank),
                      "cluster_covariance_condition": np.linalg.cond(cov),
                      "first_stage_system_rank": first_rank,
                      "smallest_squared_canonical_correlation": canonical[0]})
    names = ["respondent_age_per10", "respondent_male"] + [f"year_{t}" for t in YEARS] + p["znames"]
    coeff = pd.DataFrame(coef, index=names, columns=TERMS).rename_axis("regressor").reset_index()
    coeff.insert(0, "sample", sample)
    return table, coeff


def cross_validate(p, sample, folds):
    W, Z, D = (p[x] for x in ["W", "Z", "D"])
    allwith, allbase = np.zeros_like(D), np.zeros_like(D)
    records = []
    for f, heldout in enumerate(folds):
        test = np.isin(p["clusters"], heldout)
        train = ~test
        cb, _, _ = fit_ols(W[train], Z[train, :0], D[train])
        cf, _, rank = fit_ols(W[train], Z[train], D[train])
        allbase[test] = W[test] @ cb
        allwith[test] = np.column_stack([W[test], Z[test]]) @ cf
        for j, term in enumerate(TERMS):
            sb = float(np.sum((D[test, j] - allbase[test, j])**2))
            sf = float(np.sum((D[test, j] - allwith[test, j])**2))
            records.append({"sample": sample, "fold": f, "term": term,
                            "training_design_rank": rank, "test_communes": len(heldout),
                            "sse_controls": sb, "sse_shares": sf,
                            "relative_mse_gain": 1 - sf / sb})
    summary = []
    for j, term in enumerate(TERMS):
        sb = float(np.sum((D[:, j] - allbase[:, j])**2))
        sf = float(np.sum((D[:, j] - allwith[:, j])**2))
        total = float(np.sum(D[:, j]**2))
        summary.append({"sample": sample, "term": term,
                        "cv_within_r2_controls": 1 - sb / total,
                        "cv_within_r2_shares": 1 - sf / total,
                        "cv_relative_mse_gain": 1 - sf / sb,
                        "cv_rmse_controls": np.sqrt(sb / p["respondents"]),
                        "cv_rmse_shares": np.sqrt(sf / p["respondents"]),
                        "cv_improved_folds": sum(r["relative_mse_gain"] > 0 for r in records if r["term"] == term)})
    c = p["cells"][["cod_com", "year"]].copy()
    c.insert(0, "sample", sample)
    for j, term in enumerate(TERMS):
        c[term + "_within"] = D[:len(c), j] / np.sqrt(p["n"])
        c[term + "_cv_shares"] = allwith[:len(c), j] / np.sqrt(p["n"])
        c[term + "_cv_controls"] = allbase[:len(c), j] / np.sqrt(p["n"])
    return summary, records, c


def validate_compression():
    """Independent raw-row check for moments, coefficients, cluster covariance."""
    rng = np.random.default_rng(192)
    g = np.repeat(np.arange(8), 30)
    cells = np.repeat(np.arange(24), 10)
    zcell = rng.normal(size=(24, 4))
    x = rng.normal(size=(len(g), 2))
    y = zcell[cells] @ rng.normal(size=(4, 2)) + rng.normal(size=(24, 2))[cells]
    raw = np.column_stack([x, zcell[cells], y])
    r = raw - pd.DataFrame(raw).groupby(g).transform("mean").to_numpy()
    cm = pd.DataFrame(raw).groupby(cells).mean().to_numpy()
    cr = cm - pd.DataFrame(cm).groupby(np.repeat(np.arange(8), 3)).transform("mean").to_numpy()
    ex = []
    within = x - pd.DataFrame(x).groupby(cells).transform("mean").to_numpy()
    for j in range(8):
        v, u = linalg.eigh(within[g == j].T @ within[g == j])
        rows = np.zeros((2, 8))
        rows[:, :2] = np.sqrt(np.maximum(v, 0))[:, None] * u.T
        ex.append(rows)
    pseudo = np.vstack([cr * np.sqrt(10), *ex])
    gp = np.r_[np.repeat(np.arange(8), 3), np.repeat(np.arange(8), 2)]
    br = linalg.lstsq(r[:, :6], r[:, 6:])[0]
    bp = linalg.lstsq(pseudo[:, :6], pseudo[:, 6:])[0]
    def cov(a, b, gg):
        X, Y = a[:, :6], a[:, 6]
        inv = linalg.inv(X.T @ X)
        return inv @ cluster_cov(X, Y - X @ b[:, 0], gg) @ inv
    errors = {"moment_max_error": float(np.max(np.abs(r.T @ r - pseudo.T @ pseudo))),
              "coefficient_max_error": float(np.max(np.abs(br - bp))),
              "cluster_covariance_max_error": float(np.max(np.abs(cov(r, br, g) - cov(pseudo, bp, gp))))}
    assert max(errors.values()) < 1e-9, errors
    return errors


def validate_raw_first_stage(d, p):
    """Check the real scalar first stage against direct respondent-level OLS."""
    T = (d.year.to_numpy()[:, None] == np.array(YEARS)[None, :]).astype(float)
    raw = np.column_stack([d.edad.to_numpy() / 10, d.ismale, T,
                           d.imm_instr, d.lnrate_stock_imm])
    raw -= pd.DataFrame(raw).groupby(d.cod_com.to_numpy()).transform("mean").to_numpy()
    b, _, _ = fit_ols(raw[:, :11], raw[:, 11:12], raw[:, 12:])
    bp, _, _ = fit_ols(p["W"], p["B"], p["D"][:, :1])
    coef_error = float(np.max(np.abs(b - bp)))
    X = raw[:, :12]
    residual = raw[:, 12] - X @ b[:, 0]
    A = linalg.inv(X.T @ X)
    V = A @ cluster_cov(X, residual, d.cod_com.to_numpy()) @ A
    Xp = np.column_stack([p["W"], p["B"]])
    residualp = p["D"][:, 0] - Xp @ bp[:, 0]
    Ap = linalg.inv(Xp.T @ Xp)
    Vp = Ap @ cluster_cov(Xp, residualp, p["clusters"]) @ Ap
    cov_error = float(np.max(np.abs(V - Vp)))
    sse_relative_error = float(abs(residual @ residual - residualp @ residualp) / (residual @ residual))
    assert coef_error < 1e-8 and cov_error < 1e-8 and sse_relative_error < 1e-10
    return {"coefficient_max_error": coef_error, "cluster_covariance_max_error": cov_error,
            "residual_sse_relative_error": sse_relative_error,
            "scalar_first_stage_coefficient": float(b[-1, 0]),
            "scalar_first_stage_cluster_se": float(np.sqrt(V[-1, -1]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "rep_data/Replication/data/analysis/IV_panel.dta")
    ap.add_argument("--output", type=Path, default=ROOT / "rep_results/panel_first_stage")
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    warnings.filterwarnings("ignore", category=UnicodeWarning)
    columns = ["cod_com", "year", "edad", "ismale", "nivel", "curso", "termino",
               "lnrate_stock_imm", "rate_stock_imm", "imm_instr", "pc_19", "pc_20", "vict_agreg"] + SHARES
    d = pd.read_stata(args.data, columns=columns, convert_categoricals=False)
    d = d.astype({c: float for c in columns})
    assert np.allclose(d.lnrate_stock_imm, np.log1p(d.rate_stock_imm), atol=1e-6)
    moderators, centers = baseline_moderators(d, out)
    communes = np.sort(moderators.index.to_numpy())
    folds = np.array_split(np.random.default_rng(20261201).permutation(communes), 5)
    validation = validate_compression()
    rows, coefficients, foldrows, predictions = [], [], [], []
    for sample in ["all_eligible", "pc_19", "pc_20"]:
        needed = ["cod_com", "year", "edad", "ismale", "lnrate_stock_imm", "imm_instr"] + SHARES
        if sample != "all_eligible":
            needed.append(sample)
        q = d.dropna(subset=needed)
        p = compress(q, moderators)
        if sample == "all_eligible":
            assert q.vict_agreg.notna().all(), "Primary sample no longer equals victimization sample"
            validation["real_respondent_ols_check"] = validate_raw_first_stage(q, p)
        diag, coef = diagnostics(p, sample)
        cv, fr, pred = cross_validate(p, sample, folds)
        merged = pd.DataFrame(diag).merge(pd.DataFrame(cv), on=["sample", "term"], validate="one_to_one")
        rows.append(merged)
        coefficients.append(coef)
        foldrows.extend(fr)
        predictions.append(pred)
        # Paper's original scalar first stage is a benchmark only for A.
        W, A, B = p["W"], p["D"][:, :1], p["B"]
        _, fit, _ = fit_ols(W, B, A)
        _, reduced, _ = fit_ols(W, B[:, :0], A)
        scalar_cv, _, _ = cross_validate({**p, "Z": p["B"]}, sample, folds)
        validation[sample] = {"respondents": len(q), "cells": len(p["cells"]),
                              "raw_share_rank_after_commune_fe": 0,
                              "paper_scalar_instrument_partial_r2": float(1 - np.sum((A-fit)**2)/np.sum((A-reduced)**2)),
                              "paper_scalar_instrument_cv_mse_gain_for_A": scalar_cv[0]["cv_relative_mse_gain"]}
        print(merged[["sample", "term", "partial_r2", "shea_partial_r2", "cv_relative_mse_gain"]].to_string(index=False), flush=True)
    results = pd.concat(rows, ignore_index=True)
    results.to_csv(out / "diagnostics.csv", index=False)
    pd.concat(coefficients).to_csv(out / "first_stage_coefficients.csv", index=False)
    pd.DataFrame(foldrows).to_csv(out / "cv_folds.csv", index=False)
    pd.concat(predictions).to_csv(out / "cv_cell_predictions.csv", index=False)
    save_json(out / "validation.json", validation)
    save_json(out / "specification.json", {
        "analysis": "first stages only; no second-stage outcome model fitted",
        "source": str(args.data.relative_to(ROOT)) if args.data.is_relative_to(ROOT) else str(args.data),
        "source_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "paper_model": "Table_A4.do, panel B baseline; respondent age/gender, commune/year FE, no survey weights",
        "primary_sample": "all respondents with complete first-stage variables; equals victimization sample",
        "outcome_specific_samples": ["pc_19", "pc_20"],
        "second_stage_outcomes_used_only_to_define_samples": True,
        "A": "lnrate_stock_imm = log(1 + immigrant stock per 10,000 residents)",
        "endogenous_terms": TERMS, "center_values": centers,
        "time_moderator": "year - 2012.5 (linear)",
        "age_moderator": "2008 mean respondent age, centered at mean across 101 communes, divided by 10",
        "education_moderator": "2008 percent of respondents age 25+ completing secondary or more; centered across communes, divided by 10",
        "education_source": SOURCE_URL, "education_source_page": 2,
        "education_notes": "No numeric averaging of nivel; missing/unknown excluded; all 2008 eligible respondents used independently of outcomes",
        "excluded_instruments": "11 raw 2008 origin shares x 9 year indicators, 2009-2017; 99 instruments",
        "instrument_validity": "requires excluded share-by-year moments for the structural disturbance; first-stage fit cannot establish these",
        "fixed_effects": "commune and categorical year; moderator main effects absorbed by commune FE",
        "cluster_covariance": "CR0 by 101 communes, matching ivreg2 without small; marginal Wald chi2/df is not a conditional weak-IV F",
        "cv": "5 commune-held-out folds; each commune demeaned using its observed respondent-weighted history; tests prediction of within-commune deviations, not new-commune levels",
        "cv_scaling": "all regression column scales estimated using training folds only",
        "fold_seed": 20261201, "held_out_communes": folds,
        "cautions": ["99 instruments versus 101 communes", "marginal Wald statistics do not establish joint strength for four endogenous regressors",
                     "inference is not weak-IV-robust", "baseline moderators are measured with survey sampling error"]})
    write_report(out, results, centers, validation)


def write_report(out, results, centers, validation):
    main = results[results["sample"].eq("all_eligible")]
    lines = ["PANEL FIRST-STAGE DIAGNOSTICS", "", "No second-stage outcome regression is fitted by this script.",
             "Specification: unweighted respondent observations; individual age/gender controls; commune/year FE.",
             "Four first-stage targets: A, A*(year-2012.5), A*centered 2008 commune mean age/10,",
             "and A*centered 2008 commune secondary-completion percentage/10. A = log(1+immigrant rate).",
             "All four are projected separately onto the same controls and all 99 share-by-year instruments.",
             "Do not multiply fitted A by the moderators to construct the other fitted endogenous terms.",
             f"Age center: {centers['age_years']:.6f} years; education center: {centers['education_percentage_points']:.6f}%.",
             "", "Education: original 2008 questionnaire p.2; respondents age >=25; completed secondary or higher.",
             SOURCE_URL, "", "PRIMARY SAMPLE (also the victimization sample)",
             main[["term", "respondents", "partial_r2", "shea_partial_r2", "cv_within_r2_controls",
                   "cv_within_r2_shares", "cv_relative_mse_gain", "cv_improved_folds"]].to_string(index=False),
             "", "Partial R2: additional in-sample variation explained by excluded instruments after all controls/FE.",
             "Shea partial R2 additionally reflects collinearity of the fitted endogenous terms.",
             "CV gain = 1 - held-out SSE(shares)/held-out SSE(controls only). Negative means instruments hurt prediction.",
             "CV holds out whole communes in five fixed folds. Commune demeaning uses the held-out commune's observed",
             "history, so this is prediction of within-commune deviations, not forecasts of unknown commune levels.",
             "The compressed calculation preserves respondent weights and all within-cell control moments exactly.",
             "", "INSTRUMENT RANK AND LIMITS", "Raw time-invariant shares have rank zero after commune FE.",
             "Separate shares interacted with year indicators yield 99 excluded instruments; four targets are fitted jointly.",
             "There are only 101 commune clusters. Inspect held-out fit; high in-sample fit can reflect overfitting.",
             "The marginal cluster-Wald covariance matrices have condition numbers around 1e9: their very large",
             "Wald statistics are numerically fragile with 99 restrictions and 101 clusters. Do not treat them as",
             "credible evidence of strong instruments. Focus on the out-of-sample comparison and joint fit diagnostics.",
             "diagnostics.csv includes marginal CR0 cluster Wald chi2 tests and chi2/df. These are NOT conditional",
             "Sanderson-Windmeijer F tests, and no F>10 or Stock-Yogo cutoff should be applied to them.",
             "No first-stage diagnostic verifies exclusion or establishes precise causal heterogeneity estimates.",
             "", "ORIGINAL SCALAR BARTIK BENCHMARK (immigration first stage only)",
             f"Partial R2: {validation['all_eligible']['paper_scalar_instrument_partial_r2']:.6f}; "
             f"held-out MSE gain vs controls: {validation['all_eligible']['paper_scalar_instrument_cv_mse_gain_for_A']:.6f}.",
             "", "OUTCOME-SPECIFIC SAMPLES (outcomes determine eligibility only)",
             results.loc[~results["sample"].eq("all_eligible"),
                         ["sample", "term", "respondents", "partial_r2", "shea_partial_r2", "cv_relative_mse_gain"]].to_string(index=False),
             "", "Reproduce: python3 rep_scripts/panel_first_stage.py", "Detailed specification, source hashes, and folds: specification.json",
             "Numerical verification and scalar-paper first-stage benchmarks: validation.json"]
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Immigration", "Immigration × time", "Immigration × baseline age", "Immigration × baseline education"]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(4)
    ax.barh(y - .17, main.partial_r2, height=.3, label="In-sample partial R²", color="#366c99")
    ax.barh(y + .17, main.cv_relative_mse_gain, height=.3, label="Held-out MSE reduction vs controls", color="#c6753b")
    ax.axvline(0, color="black", linewidth=.7)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Fraction; negative held-out values mean worse prediction")
    ax.set_title("Separate share-by-year instruments: first-stage performance")
    ax.legend(loc="best", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "first_stage_performance.png", dpi=180)
    fig.savefig(out / "first_stage_performance.pdf")
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
