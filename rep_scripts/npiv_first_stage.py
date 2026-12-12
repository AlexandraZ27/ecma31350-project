"""Linear first stages on the NPIV cells, with one system weak-IV diagnostic.

Run: python3 rep_scripts/npiv_first_stage.py
Only first stages are estimated. Eleven raw shares instrument four endogenous
terms. The reported statistic is the commune-clustered Kleibergen-Paap rk Wald F,
as discussed in ref/ln-May7.pdf, printed p. 440, sections 12.3.6-12.3.7.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import linalg
import statsmodels.api as sm
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "npiv/neural"))
from panel import DATA, SHARES, load_cells, save_json
# Reuse only the validated 2008 education/age construction, not the old model.
from panel_first_stage import baseline_moderators, TERMS, SOURCE_URL

METHOD_URL = "https://bashtage.github.io/linearmodels/devel/iv/iv/linearmodels.iv.common.kleibergen_paap_f.html"
warnings.filterwarnings("ignore", message=r"(divide by zero|overflow|invalid value) encountered in matmul", category=RuntimeWarning)


def kp_wald_f(D, Z, W, clusters):
    """KP rank-(m-1) Wald F using QR canonical correlations and cluster scores.

    This is the residual-score, rank-test construction, NOT the Wald test that
    every excluded-instrument coefficient is zero. QR changes only the bases
    relative to the Cholesky construction documented by linearmodels/ranktest.
    Use the ivreg2 finite-sample scaling for the clustered rk Wald F.
    """
    n, k = Z.shape
    m, c = D.shape[1], W.shape[1]
    Qw = linalg.qr(W, mode="economic")[0]
    dr, zr = D - Qw @ (Qw.T @ D), Z - Qw @ (Qw.T @ Z)
    if np.linalg.matrix_rank(W) != c or np.linalg.matrix_rank(zr) != k:
        raise ValueError("Controls or residualized instruments are rank deficient.")
    if np.linalg.matrix_rank(dr) != m or k < m:
        raise ValueError("Endogenous terms are collinear or too numerous for the instruments.")
    Qd = linalg.qr(dr, mode="economic")[0]
    Qz = linalg.qr(zr, mode="economic")[0]
    theta = Qz.T @ Qd
    left, singular, right_t = linalg.svd(theta, full_matrices=True)
    left_null, right_null = left[:, m-1:], right_t.T[:, -1:]
    lam = (left_null.T @ theta @ right_null).ravel()
    residual = Qd - Qz @ theta
    scores = (Qz @ left_null) * (residual @ right_null)
    ids, group = np.unique(clusters, return_inverse=True)
    G = len(ids)
    summed = np.zeros((G, k-m+1))
    np.add.at(summed, group, scores)
    covariance = summed.T @ summed
    if np.linalg.matrix_rank(covariance) != k-m+1:
        raise ValueError("Cluster covariance is singular; cannot report the KP statistic.")
    wald = float(lam @ linalg.solve(covariance, lam, assume_a="pos"))
    correction = G / (G-1) * (n-1) / (n-k-c)
    return {"kleibergen_paap_rk_wald_f": wald / correction / k,
            "unscaled_rank_wald": wald, "excluded_instruments": k,
            "endogenous_terms": m, "exogenous_columns": c,
            "cells": n, "communes": G, "cluster_correction": correction,
            "rank_covariance_dimension": k-m+1,
            "rank_covariance_condition": float(np.linalg.cond(covariance)),
            "squared_partial_canonical_correlations": (singular**2).tolist(),
            "p_value": None,
            "p_value_note": "Weak-identification diagnostic; no ordinary F-test p-value or Stock-Yogo cutoff supplied."}


def validate(D, Z, W, clusters, statistic):
    """Check reduction to a known test and invariance to full-rank reparameterization."""
    X = np.column_stack([W, Z])
    fit = sm.OLS(D[:, 0], X).fit(cov_type="cluster",
        cov_kwds={"groups": clusters, "use_correction": True, "df_correction": True})
    R = np.column_stack([np.zeros((Z.shape[1], W.shape[1])), np.eye(Z.shape[1])])
    scalar_expected = float(fit.f_test(R).fvalue)
    scalar_actual = kp_wald_f(D[:, :1], Z, W, clusters)["kleibergen_paap_rk_wald_f"]
    assert np.isclose(scalar_actual, scalar_expected, rtol=1e-10, atol=1e-10)
    rng = np.random.default_rng(20261201)
    transform = linalg.qr(rng.normal(size=(D.shape[1], D.shape[1])))[0]
    rotated = kp_wald_f(D @ transform, Z[:, ::-1], W, clusters)["kleibergen_paap_rk_wald_f"]
    assert np.isclose(rotated, statistic, rtol=1e-10, atol=1e-10)
    # Independent minimum-generalized-eigenvalue calculation of canonical roots.
    dr = D - W @ linalg.lstsq(W, D)[0]
    zr = Z - W @ linalg.lstsq(W, Z)[0]
    fitted = zr @ linalg.lstsq(zr, dr)[0]
    roots = linalg.eigvalsh(fitted.T @ fitted, dr.T @ dr)
    result = kp_wald_f(D, Z, W, clusters)
    assert np.allclose(roots[::-1], result["squared_partial_canonical_correlations"], atol=1e-12)
    return {"single_endogenous_reduction_absolute_error": abs(scalar_actual-scalar_expected),
            "basis_invariance_absolute_error": abs(rotated-statistic),
            "canonical_roots_independently_verified": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcome", default="pc_19", choices=["pc_19", "pc_20", "vict_agreg"])
    args = parser.parse_args()
    out = ROOT / "rep_results/npiv_first_stage" / args.outcome
    out.mkdir(parents=True, exist_ok=True)
    c, meta = load_cells(args.outcome)
    saved = pd.read_csv(ROOT / f"npiv/neural/full_neural/{args.outcome}/cells_primary.csv")
    check_cols = ["cod_com", "year", "A", "age", "male_share"] + SHARES
    assert np.allclose(c[check_cols], saved[check_cols], rtol=0, atol=1e-12)
    raw = pd.read_stata(DATA, columns=["cod_com", "year", "edad", "nivel", "termino"],
                       convert_categoricals=False)
    moderators, centers = baseline_moderators(raw, out)
    c = c.merge(moderators, on="cod_com", validate="many_to_one", sort=False)
    W = np.column_stack([np.ones(len(c)), c[["age", "male_share"]],
                         pd.get_dummies(c.year, drop_first=True, dtype=float)])
    controls = ["constant", "mean_age", "male_share"] + [f"year_{y}" for y in sorted(c.year.unique())[1:]]
    Z = c[SHARES].to_numpy(float)
    D = np.column_stack([c.A, c.A*(c.year-centers["year"]),
                         c.A*c.age_centered_per10, c.A*c.education_centered_per10pp])
    X = np.column_stack([W, Z])
    coefficients = linalg.lstsq(X, D)[0]
    predicted = X @ coefficients
    residual = D - predicted
    assert np.isfinite(predicted).all()
    result = kp_wald_f(D, Z, W, c.cod_com.to_numpy())
    result["sample"] = args.outcome
    verification = validate(D, Z, W, c.cod_com.to_numpy(), result["kleibergen_paap_rk_wald_f"])
    verification["matches_saved_npiv_cells"] = True
    pred = c[["cod_com", "year"]].copy()
    for j, name in enumerate(TERMS):
        pred[name] = D[:, j]
        pred[f"fitted_{name}"] = predicted[:, j]
        pred[f"residual_{name}"] = residual[:, j]
    pred.to_csv(out / "first_stage_predictions.csv", index=False)
    pd.DataFrame(coefficients, index=controls+SHARES, columns=TERMS).rename_axis("regressor").to_csv(out / "first_stage_coefficients.csv")
    restricted = D - W @ linalg.lstsq(W, D)[0]
    pd.DataFrame({"term": TERMS, "partial_r2": 1-(residual**2).sum(axis=0)/(restricted**2).sum(axis=0)}).to_csv(out / "fit.csv", index=False)
    save_json(out / "weak_instrument_diagnostic.json", result)
    save_json(out / "validation.json", verification)
    save_json(out / "specification.json", {
        "analysis": "First stages only; no second-stage model fitted",
        "sample": meta, "cell_weighting": "equal", "controls": controls,
        "instruments": SHARES, "endogenous_terms": TERMS, "centers": centers,
        "baseline_age": "Mean respondent age in each commune in 2008; centered and divided by 10",
        "baseline_education": "2008 percent completing secondary or higher among respondents 25+; centered and divided by 10",
        "baseline_education_source": SOURCE_URL,
        "first_stage_commune_fixed_effects": False,
        "fixed_effects_note": "Matches NPIV density inputs. Raw shares are time invariant and would be absorbed by commune FE; this diagnostic does not establish identification of an FE-2SLS model.",
        "notes_reference": "ref/ln-May7.pdf, printed p. 440, sections 12.3.6-12.3.7 (PDF page 441)",
        "method_reference": METHOD_URL,
        "source_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "moderator_helper_sha256": hashlib.sha256((ROOT / "rep_scripts/panel_first_stage.py").read_bytes()).hexdigest()})
    report = ["NPIV-SAMPLE LINEAR FIRST STAGES: SYSTEM WEAK-INSTRUMENT DIAGNOSTIC", "",
        f"Sample: {args.outcome}; 1,010 equally weighted commune-year cells, 101 communes, 2008-2017.",
        "Four endogenous terms: immigration, immigration x time, immigration x 2008 age, immigration x 2008 education.",
        "Excluded instruments: 11 raw origin shares, entered separately in every first stage.",
        "Controls: constant, current cell mean age and male share, categorical year.",
        "Commune fixed effects omitted, matching NPIV's first stage; they would absorb all eleven raw shares.", "",
        f"Commune-clustered Kleibergen-Paap rk Wald F = {result['kleibergen_paap_rk_wald_f']:.6f}",
        "One system diagnostic for the rank/strength of the four first stages, not an omnibus zero-coefficient test.",
        "This low value flags weak identification of the four-term system.",
        "The notes warn that Stock-Yogo critical values do not apply to the clustered KP statistic.",
        "No ordinary F-test p-value is reported, and F > 10 is not treated as a formal decision rule.", "",
        "Reference: ref/ln-May7.pdf, printed p. 440, sections 12.3.6-12.3.7 (PDF page 441).",
        "Implementation/scaling: " + METHOD_URL,
        "Validated scalar reduction against statsmodels, basis invariance, canonical roots, and exact NPIV sample matching.",
        "Predictions and coefficients saved for all four endogenous terms; no second stage fitted.",
        "Reproduce: python3 rep_scripts/npiv_first_stage.py --outcome " + args.outcome]
    (out / "report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report[:12]))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
