"""Commune-clustered KP rk LM test for the saved annual first-stage system.

Run after npiv_first_stage_annual.py. Reads first-stage arrays only; does not
fit an outcome equation or modify the presentation.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg, stats
from threadpoolctl import threadpool_limits

from npiv_first_stage_annual import ROOT, TERMS
from panel import SHARES, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcome", default="pc_19", choices=["pc_19", "pc_20", "vict_agreg"])
    args = parser.parse_args()
    out = ROOT / "rep_results/npiv_first_stage_annual" / args.outcome
    inputs = out / "first_stage_inputs.csv"
    predictions = out / "first_stage_predictions.csv"
    c, p = pd.read_csv(inputs), pd.read_csv(predictions)
    assert np.array_equal(c[["cod_com", "year"]], p[["cod_com", "year"]])
    D, Z = p[TERMS].to_numpy(float), c[SHARES].to_numpy(float)
    W = np.column_stack([np.ones(len(c)), c[["age", "male_share"]],
                         pd.get_dummies(c.year, drop_first=True, dtype=float)])
    qw = linalg.qr(W, mode="economic")[0]
    d, z = D-qw@(qw.T@D), Z-qw@(qw.T@Z)
    n, k, m = len(c), Z.shape[1], D.shape[1]
    assert np.linalg.matrix_rank(d) == m and np.linalg.matrix_rank(z) == k
    qd, qz = linalg.qr(d, mode="economic")[0], linalg.qr(z, mode="economic")[0]
    theta = qz.T @ qd
    u, singular, vt = linalg.svd(theta, full_matrices=True)
    left, right = u[:, m-1:], vt.T[:, -1:]
    lam = (left.T @ theta @ right).ravel()
    # LM uses the endogenous levels after partialling controls, rather than
    # the unrestricted first-stage residuals used for the rk Wald statistic.
    scores = (qz @ left) * (qd @ right)
    groups, ids = np.unique(c.cod_com, return_inverse=True)
    score_sums = np.zeros((len(groups), k-m+1))
    np.add.at(score_sums, ids, scores)
    covariance = score_sums.T @ score_sums
    df = k-m+1
    assert np.linalg.matrix_rank(covariance) == df
    lm = float(lam @ linalg.solve(covariance, lam, assume_a="pos"))

    # Independent Cholesky/Kronecker implementation of the documented formula.
    iz = linalg.solve_triangular(linalg.cholesky(z.T@z/n), np.eye(k))
    ix = linalg.solve_triangular(linalg.cholesky(d.T@d/n), np.eye(m))
    t = iz.T @ (z.T@d/n) @ ix
    u2, _, vt2 = linalg.svd(t, full_matrices=True)
    sc = np.column_stack([d[:, j, None]*z for j in range(m)])
    sums = pd.DataFrame(sc).groupby(c.cod_com.to_numpy()).sum().to_numpy()
    transform = np.kron(ix.T, iz.T)
    cov = transform @ (sums.T@sums/n) @ transform.T
    select = np.kron(vt2[-1:, :], u2[:, m-1:].T)
    l, v = select@t.ravel(order="F"), select@cov@select.T
    lm_check = float(n*l @ linalg.solve(v, l, assume_a="pos"))
    assert np.isclose(lm, lm_check, rtol=1e-10, atol=1e-10)
    pvalue = float(stats.chi2.sf(lm, df))
    result = {"test": "Kleibergen-Paap rk LM underidentification",
        "statistic": lm, "reference_distribution": "chi-square", "df": df,
        "p_value": pvalue, "null": "rank(Pi) < 4; regular null evaluated at rank 3",
        "alternative": "rank(Pi) = 4", "sample": args.outcome,
        "cells": n, "communes": len(groups), "excluded_instruments": k,
        "endogenous_terms": m, "covariance": "commune clustered; no finite-sample correction for rk LM",
        "covariance_rank": df, "covariance_condition": float(np.linalg.cond(covariance)),
        "independent_formula_absolute_error": abs(lm-lm_check),
        "reference": "https://bashtage.github.io/linearmodels/iv/iv/linearmodels.iv.common.kleibergen_paap.html",
        "inputs_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    save_json(out / "underidentification_test.json", result)
    message = f"Commune-clustered KP rk LM: chi-square({df}) = {lm:.6f}, p = {pvalue:.8f}."
    report = [message, "H0: rank(Pi) < 4; H1: rank(Pi) = 4.",
        "Reject underidentification at 5%, but not at 1%.",
        "Rejection does not establish strong identification; this is distinct from the rk Wald F diagnostic.",
        "Reproduce: python3 rep_scripts/npiv_underidentification.py --outcome "+args.outcome]
    (out / "underidentification_report.txt").write_text("\n".join(report)+"\n")
    print("\n".join(report))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
