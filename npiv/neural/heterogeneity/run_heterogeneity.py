"""Expanded neural NPIV fit with education, and prespecified heterogeneous AMTEs.

    Y_mt = alpha_m + b_t + g(A_mt, age_mt, male_share_mt, educ_mt, year) + u_mt

Same estimator, tuning grids, folds, seeds and loss criteria as full_neural/, with
education added to BOTH stages through a named feature list (features.py).
The baseline modules are imported unchanged; full_neural/ is never written to.

Specifications (--spec):
  baseline_educ  (primary)    educ = commune 2008 share 25+ with completed secondary, carried forward
  annual_educ    (secondary)  educ = same share measured in each commune-year
Age is annual mean respondent age in both, as in the current fit.

Run from the repository root, e.g.
  .venv/bin/python npiv/neural/heterogeneity/run_heterogeneity.py --spec baseline_educ --check-only
  .venv/bin/python npiv/neural/heterogeneity/run_heterogeneity.py --spec baseline_educ --outcomes pc_19 --quick --output /tmp/het_smoke
  .venv/bin/python npiv/neural/heterogeneity/run_heterogeneity.py --spec baseline_educ
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402  (also puts npiv/neural on sys.path)
import education as E  # noqa: E402
import targets as T  # noqa: E402
b, h, n = F.b, F.h, F.n
from threadpoolctl import threadpool_limits  # noqa: E402

DEFAULT_OUT = F.NEURAL / "full_neural_heterogeneity"
MODERATORS = {
    "baseline_educ": {"age": {"column": "age", "kind": "annual"},
                      "educ": {"column": "educ_sec_2008", "kind": "baseline"}},
    "annual_educ": {"age": {"column": "age", "kind": "annual"},
                    "educ": {"column": "educ_sec", "kind": "annual"}},
}
QUICK = {"DENSITY_ARCHITECTURES": [(16,)], "MIXTURES": [3], "DENSITY_STEPS": [0, 50], "DENSITY_SEEDS": [127],
         "ARCHITECTURES": [(8,)], "CHECKPOINTS": [0, 50], "CV_INITIALIZATIONS": [17],
         "FINAL_INITIALIZATIONS": [101, 211]}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def apply_quick():
    for k in ["DENSITY_ARCHITECTURES", "MIXTURES", "DENSITY_STEPS", "DENSITY_SEEDS"]:
        setattr(n, k, QUICK[k])
    for k in ["ARCHITECTURES", "CHECKPOINTS", "CV_INITIALIZATIONS", "FINAL_INITIALIZATIONS"]:
        setattr(h, k, QUICK[k])


def load(outcome, moderators_csv):
    d, meta = b.load_cells(outcome, "raw_shares")
    m = pd.read_csv(moderators_csv)
    m = m.loc[m.outcome == outcome, ["cod_com", "year", "educ_sec", "educ_sec_2008", "educ_valid", "educ_missing"]]
    before = len(d)
    d = d.merge(m, on=["cod_com", "year"], how="left", validate="one_to_one")
    assert len(d) == before == 1010 and d[["educ_sec", "educ_sec_2008"]].notna().all().all(), \
        "Education moderators do not cover the 1,010-cell reference sample"
    d.attrs["instrument_mode"] = "raw_shares"
    meta["education_min_valid_per_cell"] = int(d.educ_valid.min())
    return d, meta


def finite_difference_check(model, s, eps=1e-6):
    rows = np.linspace(0, len(s) - 1, 25).astype(int);x = s[rows]
    up, dn = x.copy(), x.copy();up[:, 0] += eps;dn[:, 0] -= eps
    fd = (h.evaluate(model, up)[0] - h.evaluate(model, dn)[0]) / (2 * eps)
    analytic = h.evaluate(model, x)[1]
    err = float(np.max(np.abs(fd - analytic) / (1 + np.abs(analytic))))
    assert err < 1e-6, f"Analytic treatment derivative disagrees with finite difference ({err:g})"
    # Changing only the year (main-effect channel) must not move the A-derivative through any FE:
    # FE are outside g, so the derivative depends only on g's inputs.
    return err


def fit_final(d, selected, seed, nodes, out):
    """baseline fit_final without the fixed 3-coordinate time profiles."""
    config, tuning, density, fold_models = n.tune_density(d, b.folds(d, seed), True)
    b.save_json(out / "density_selection.json", tuning)
    for j, models in enumerate(fold_models):
        n.save_models(out / f"density_crossfit_{j}.npz", models)
    np.savez_compressed(out / "density_crossfit_predictions.npz", **density)
    a, q = n.quadrature(density, nodes);a2, q2 = n.hermite_quadrature(density, 64)
    s = b.inputs(d)[0];p = b.Absorb(d);scale_y = max(float(np.std(p.project(d.y.to_numpy()))), 1e-10)
    models, values, derivs, moments, fits = [], [], [], [], []
    for init in h.FINAL_INITIALIZATIONS:
        model, history = n.train_outcome(d, a, q, selected[0], init, selected[1])
        value, deriv = h.evaluate(model, s);moment = n.integrate(model, s, a, q)
        error = float(np.sqrt(np.mean((moment - n.integrate(model, s, a2, q2)) ** 2)))
        if error > 1e-3 * scale_y:
            raise ValueError(f"Quadrature error {error:g}; increase --nodes")
        fd = finite_difference_check(model, s)
        models.append(model);values.append(value);derivs.append(deriv);moments.append(moment)
        fits.append({"initialization": init, "average_derivative_all_cells": float(deriv.mean()),
                     "training_integrated_MSE": history[selected[1]]["training_integrated_MSE"],
                     "quadrature_RMSE_versus_Hermite64": error, "finite_difference_max_rel_error": fd})
        print(f"  final initialization {init}: full-panel derivative {deriv.mean():.6g}", flush=True)
    n.save_models(out / "models_primary.npz", models)
    g = np.mean(values, axis=0);deriv = np.mean(derivs, axis=0);moment = np.mean(moments, axis=0)
    nuisance = np.linalg.lstsq(p.D, d.y.to_numpy() - moment, rcond=None)[0]
    cells = d.copy();cells["g_component"] = g;cells["marginal_effect"] = deriv
    cells["initialization_min_not_CI"] = np.min(derivs, axis=0);cells["initialization_max_not_CI"] = np.max(derivs, axis=0)
    cells["commune_fixed_effect_component"] = p.D[:, :p.n_communes] @ nuisance[:p.n_communes]
    cells["year_main_effect_inside_f"] = p.D[:, p.n_communes:] @ nuisance[p.n_communes:]
    cells["integrated_g_component"] = moment
    return models, cells, fits, a.shape[1], float(np.mean(p.project(d.y.to_numpy() - moment) ** 2))


def validate_targets(t, cells, defs):
    """Aggregates must equal means of the saved cell derivatives."""
    me = cells.marginal_effect.to_numpy()
    assert np.isclose(t["overall/full_panel"], me.mean(), atol=1e-12)
    for y in defs["years"]:
        assert np.isclose(t[f"year_observed/{y}"], me[cells.year == y].mean(), atol=1e-12)
    for name, mod in defs["moderators"].items():
        g = T.assign_groups(cells, mod)
        for k in T.GROUPS:
            assert np.isclose(t[f"group/{name}/{k}"], me[g == k].mean(), atol=1e-12)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", choices=list(F.SPECS), default="baseline_educ")
    ap.add_argument("--outcomes", nargs="+", default=list(b.OUTCOMES), choices=list(b.OUTCOMES))
    ap.add_argument("--output", type=Path, default=None, help="default full_neural_heterogeneity/<spec>")
    ap.add_argument("--nodes", type=int, default=64)
    ap.add_argument("--reuse-density", action="store_true")
    ap.add_argument("--quick", action="store_true", help="SMOKE TEST ONLY: tiny grids, not a reportable fit")
    ap.add_argument("--check-only", action="store_true", help="build/validate moderators and features; no fitting")
    ap.add_argument("--allow-unverified-source", action="store_true", help="testing only; skips the source hash check")
    args = ap.parse_args()
    out = args.output or DEFAULT_OUT / (args.spec + ("_quick" if args.quick else ""))
    if out.resolve() == (F.NEURAL / "full_neural").resolve() or (F.NEURAL / "full_neural").resolve() in out.resolve().parents:
        raise SystemExit("Refusing to write inside the reference full_neural/ directory")
    out.mkdir(parents=True, exist_ok=True);started = time.time()
    if args.quick:
        apply_quick()
    reference = json.loads((F.NEURAL / "reference_design.json").read_text())
    source_sha = sha(b.DATA)
    if source_sha != reference["source_sha256"] and not args.allow_unverified_source:
        raise SystemExit("IV_panel.dta does not match the reference source hash")
    n.torch.set_num_threads(2);n.torch.set_num_interop_threads(1)
    controls = F.SPECS[args.spec];moderators = MODERATORS[args.spec]
    with threadpool_limits(limits=2):
        checks = {"baseline_numerical_self_checks": n.self_checks()}
        mod_dir = out / "moderators"
        edu_audit = E.write_moderator_files(mod_dir, args.outcomes)
        moderators_csv = mod_dir / "education_moderators.csv"
        results = {}
        for outcome in args.outcomes:
            print(outcome, flush=True);od = out / outcome;od.mkdir(exist_ok=True)
            d, meta = load(outcome, moderators_csv)
            checks[f"{outcome}_feature_equivalence"] = F.baseline_equivalence_check(d)
            F.install(controls);manifest = F.manifest(d, controls)
            assert b.inputs(d)[0].shape[1] == len(controls) + 2
            assert n.density_inputs(d, n.density_scaling(d, True)).shape[1] == manifest["counts"]["density_with_shares"]
            assert n.density_inputs(d, n.density_scaling(d, False)).shape[1] == manifest["counts"]["density_without_shares"]
            b.save_json(od / "feature_manifest.json", manifest)
            defs = T.define(d, moderators, controls);b.save_json(od / "target_definitions.json", defs)
            print(f"  support: year curve {defs['year_curve']['reference_count']} profiles; " +
                  "; ".join(f"{k} curve {v['reference_count']}" for k, v in defs["moderators"].items()), flush=True)
            if args.check_only:
                results[outcome] = {"data": meta, "feature_manifest": manifest};continue
            selected, selection, diagnostics = n.tune_pipeline(d, reference["seed"], args.nodes, od, args.reuse_density)
            models, cells, fits, nodes_used, mse = fit_final(d, selected, reference["seed"], args.nodes, od)
            t, counts, deriv = T.compute(models, cells, defs, h.evaluate)
            assert np.allclose(deriv, cells.marginal_effect)
            for name, mod in defs["moderators"].items():
                cells[f"group_{name}"] = T.assign_groups(cells, mod)
            validate_targets(t, cells, defs)
            cells.to_csv(od / "cells_primary.csv", index=False)
            pd.DataFrame({"target": list(t), "point_estimate": list(t.values())}).to_csv(od / "targets_point.csv", index=False)
            b.save_json(od / "group_counts.json", counts)
            results[outcome] = {"data": meta, "feature_manifest": manifest, "network_selection": selection,
                                "first_stage_diagnostics": {k: diagnostics[k] for k in diagnostics if k != "folds"},
                                "selected": {"hidden": list(selected[0]), "steps": selected[1]},
                                "final_initializations": list(h.FINAL_INITIALIZATIONS), "initialization_fits": fits,
                                "quadrature_nodes": nodes_used, "ensemble_training_integrated_MSE": mse,
                                "targets": t, "group_counts": counts}
            fs = diagnostics
            print(f"  MDN NLL with/without shares {fs['with_shares']['density_NLL']:.5f} / "
                  f"{fs['without_shares']['density_NLL']:.5f}; full-panel AMTE {t['overall/full_panel']:.5f}", flush=True)
            b.save_json(out / "results.json", {
                "method": "full_neural_panel_DeepIV_heterogeneity", "spec": args.spec, "controls": controls,
                "moderators": moderators, "quick_smoke_test_not_reportable": args.quick,
                "quick_settings": QUICK if args.quick else None,
                "grids": {"density_architectures": n.DENSITY_ARCHITECTURES, "mixtures": n.MIXTURES,
                          "density_steps": n.DENSITY_STEPS, "density_seeds": n.DENSITY_SEEDS,
                          "outcome_architectures": h.ARCHITECTURES, "outcome_checkpoints": h.CHECKPOINTS,
                          "cv_initializations": h.CV_INITIALIZATIONS, "final_initializations": h.FINAL_INITIALIZATIONS},
                "seed": reference["seed"], "quadrature_start_nodes": args.nodes, "source_sha256": source_sha,
                "source_verified_against_reference": source_sha == reference["source_sha256"],
                "moderators_sha256": sha(moderators_csv), "education_audit": edu_audit,
                "code_sha256": {f: sha(HERE / f) for f in ["run_heterogeneity.py", "features.py", "education.py", "targets.py"]}
                               | {f: sha(F.NEURAL / f) for f in ["run_full_neural.py", "panel.py", "outcome_network.py"]},
                "environment": {"python": sys.version, "torch": n.torch.__version__, "numpy": np.__version__},
                "checks": checks, "elapsed_seconds": time.time() - started, "outcomes": results})
        if args.check_only:
            b.save_json(out / "check_only.json", {"checks": checks, "outcomes": results, "education_audit": edu_audit})
    print(f"Saved {out}; elapsed {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
