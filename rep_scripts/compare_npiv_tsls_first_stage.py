"""Compare saved neural diagnostics with OLS on exactly the same held-out cells.

Run from the project root: python3 rep_scripts/compare_npiv_tsls_first_stage.py
The linear conditional mean is the treatment-level first stage used by TSLS.
A homoskedastic Gaussian working density supplies its additional density score;
this distributional assumption is not required for TSLS itself.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import lstsq


ROOT = Path(__file__).resolve().parents[1]
OUTCOMES = ("pc_19", "pc_20", "vict_agreg")


def aggregate(folds, specification):
    scores = [fold[specification] for fold in folds]
    return {
        "density_NLL": float(np.average(
            [score["density_NLL"] for score in scores],
            weights=[fold["test_n"] for fold in folds])),
        "mean_prediction_R2": 1 - sum(s["mean_prediction_SSE"] for s in scores)
        / sum(s["mean_baseline_SSE"] for s in scores),
    }


def gains(scores, folds):
    return {
        **scores,
        "density_loss_improvement": scores["without_shares"]["density_NLL"]
        - scores["with_shares"]["density_NLL"],
        "mean_prediction_R2_improvement": scores["with_shares"]["mean_prediction_R2"]
        - scores["without_shares"]["mean_prediction_R2"],
        "folds_with_density_loss_improvement": sum(
            f["without_shares"]["density_NLL"] > f["with_shares"]["density_NLL"]
            for f in folds),
    }


def compare(outcome):
    source = ROOT / "npiv/neural/full_neural" / outcome
    paths = [source / "cells_primary.csv", source / "first_stage_diagnostics.json"]
    cells = pd.read_csv(paths[0])
    neural = json.loads(paths[1].read_text())
    shares = [name for name in cells if name.startswith("share2008_")]
    assert len(shares) == 11
    assert not cells.duplicated(["cod_com", "year"]).any()
    a = cells.A.to_numpy()
    controls = np.column_stack([
        np.ones(len(cells)), cells[["age", "male_share"]],
        pd.get_dummies(cells.year, drop_first=True, dtype=float)])
    designs = {"without_shares": controls,
               "with_shares": np.column_stack([controls, cells[shares]])}
    all_communes = set(cells.cod_com)
    coverage = np.zeros(len(cells), dtype=int)
    folds = []
    for saved in neural["folds"]:
        train_ids, test_ids = set(saved["train_communes"]), set(saved["test_communes"])
        assert not train_ids & test_ids
        assert train_ids | test_ids == all_communes
        train = cells.cod_com.isin(train_ids).to_numpy()
        test = cells.cod_com.isin(test_ids).to_numpy()
        assert test.sum() == saved["test_n"]
        coverage += test
        baseline_sse = float(np.sum((a[test] - a[train].mean()) ** 2))
        fold = {key: saved[key] for key in
                ("fold", "test_n", "train_communes", "test_communes")}
        for name, x in designs.items():
            assert np.isfinite(x).all() and np.isfinite(a).all()
            beta, _, rank, _ = lstsq(x[train], a[train])
            assert rank == x.shape[1]
            # einsum avoids spurious macOS BLAS matmul floating-point warnings.
            train_residual = a[train] - np.einsum("ij,j->i", x[train], beta)
            residual = a[test] - np.einsum("ij,j->i", x[test], beta)
            variance = float(np.mean(train_residual ** 2))
            assert variance > 0 and np.isfinite(residual).all()
            # Reconstruct the denominator of the saved NPIV score independently.
            assert np.isclose(baseline_sse, saved[name]["mean_baseline_SSE"],
                              rtol=1e-12, atol=1e-10)
            fold[name] = {
                "density_NLL": float(np.mean(
                    0.5 * (np.log(2 * np.pi * variance) + residual ** 2 / variance))),
                "mean_prediction_SSE": float(np.sum(residual ** 2)),
                "mean_baseline_SSE": baseline_sse,
                "training_residual_variance_MLE": variance,
                "training_cells": int(train.sum()),
                "design_rank": int(rank),
            }
        folds.append(fold)
    assert np.all(coverage == 1)
    neural_scores = {name: aggregate(neural["folds"], name) for name in designs}
    for name, scores in neural_scores.items():
        for metric, value in scores.items():
            assert np.isclose(value, neural[name][metric], rtol=1e-12, atol=1e-12)
    neural_result = gains(neural_scores, neural["folds"])
    assert neural_result["folds_with_density_loss_improvement"] == neural[
        "folds_with_density_loss_improvement"]
    return {
        "cells": len(cells), "communes": len(all_communes),
        "sources_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in paths},
        "NPIV": neural_result,
        "TSLS": gains({name: aggregate(folds, name) for name in designs}, folds),
        "TSLS_folds": folds,
    }


def main():
    output = ROOT / "rep_results/npiv_first_stage_comparison/diagnostics.json"
    result = {
        "specification": {
            "target": "A: log(1 + immigrant stock per 10,000 inhabitants)",
            "controls": "Intercept, mean age, male share, and year indicators",
            "instruments": "Eleven raw 2008 origin shares, as in the saved NPIV fit",
            "linear_mean": "OLS first stage for A; same controls as npiv_first_stage.py",
            "linear_density": "Gaussian working density; variance = training RSS / training n",
            "folds": "Exactly the five saved commune folds; every cell scored once",
            "neural_tuning": "Saved nested tuning, separately with and without instruments",
            "weights": "Equal weight per held-out commune-year cell",
            "units": "Natural logarithms; original treatment units",
            "scope": "Treatment levels, no commune effects; not partial R2 or weak-IV tests",
        },
        "outcomes": {outcome: compare(outcome) for outcome in OUTCOMES},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for outcome, data in result["outcomes"].items():
        for model in ("NPIV", "TSLS"):
            s = data[model]
            print(outcome, model, "NLL(no, with, gain):",
                  *(f"{v:.3f}" for v in (s["without_shares"]["density_NLL"],
                                         s["with_shares"]["density_NLL"],
                                         s["density_loss_improvement"])),
                  "R2(no, with, gain):",
                  *(f"{v:.3f}" for v in (s["without_shares"]["mean_prediction_R2"],
                                         s["with_shares"]["mean_prediction_R2"],
                                         s["mean_prediction_R2_improvement"])),
                  "gain folds:", s["folds_with_density_loss_improvement"])


if __name__ == "__main__":
    main()
