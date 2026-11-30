"""Commune pairs bootstrap for the expanded heterogeneity fit.

Mirrors bootstrap_full_neural.py: whole commune histories resampled within the
original fold strata, distinct FE IDs per copy, all cross-fitted MDNs and all
outcome initializations refitted, selected architectures/stopping/seeds fixed
(conditional-on-selection approximation). Differences from the baseline:

  * the model source is a parameter (--source), read by every worker;
  * each draw stores the FULL ordered target vector from targets.compute, so every
    group average, curve point and paired contrast comes from the same refit;
  * group cutoffs, curve grids and reference profiles are FIXED evaluation targets
    taken from the original sample (target_definitions.json);
  * each draw records a compatibility hash; resuming refuses incompatible draws.

  .venv/bin/python npiv/neural/heterogeneity/bootstrap_heterogeneity.py --spec baseline_educ --check-only
  .venv/bin/python npiv/neural/heterogeneity/bootstrap_heterogeneity.py --spec baseline_educ --replicates 399 --workers 4
  .venv/bin/python npiv/neural/heterogeneity/bootstrap_heterogeneity.py --spec baseline_educ --summarize-only --replicates 399
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1");os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402
import targets as T  # noqa: E402
b, h, n = F.b, F.h, F.n
from mixture_quadrature import mixture_gauss  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

BOOT_SEED = 20261127  # distinct from the baseline bootstrap seed 20261126
STATE = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compatibility(source):
    r = json.loads((source / "results.json").read_text())
    parts = {"results": sha(source / "results.json"), "boot_seed": BOOT_SEED, "runner": sha(Path(__file__)),
             "targets": sha(HERE / "targets.py"), "features": sha(HERE / "features.py"),
             **{f"{o}_definitions": sha(source / o / "target_definitions.json") for o in r["outcomes"]}}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest(), parts


def setup_worker(source):
    source = Path(source)
    n.torch.set_num_threads(1)
    try:
        n.torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    r = json.loads((source / "results.json").read_text())
    F.install(r["controls"])
    # Restore every setting the point fit used. Density seeds matter for the refit:
    # the ensemble width (seeds x components) and the fitted density depend on them.
    g = r["grids"]
    n.DENSITY_SEEDS = list(g["density_seeds"])
    n.DENSITY_ARCHITECTURES = [tuple(x) for x in g["density_architectures"]]
    n.MIXTURES = list(g["mixtures"]);n.DENSITY_STEPS = list(g["density_steps"])
    h.ARCHITECTURES = [tuple(x) for x in g["outcome_architectures"]]
    h.CHECKPOINTS = list(g["outcome_checkpoints"]);h.CV_INITIALIZATIONS = list(g["cv_initializations"])
    h.FINAL_INITIALIZATIONS = list(g["final_initializations"])
    STATE.update(source=source, results=r, data={}, defs={}, compat=compatibility(source)[0])
    for name in r["outcomes"]:
        d = pd.read_csv(source / name / "cells_primary.csv");d.attrs["instrument_mode"] = "raw_shares"
        STATE["data"][name] = d
        STATE["defs"][name] = json.loads((source / name / "target_definitions.json").read_text())


def sample_communes(d, replicate, seed, identity=False):
    rng = np.random.default_rng(BOOT_SEED + replicate);rows, draws, clone = [], [], 0
    for fold, held in enumerate(b.folds(d, seed)):
        ids = np.sort(d.loc[held, "cod_com"].unique())
        for src in (ids if identity else rng.choice(ids, len(ids), replace=True)):
            block = d.loc[d.cod_com == src].copy()
            block["source_commune"] = int(src);block["cod_com"] = clone;block["bootstrap_fold"] = fold
            rows.append(block);draws.append({"copy": clone, "source_commune": int(src), "fold": fold});clone += 1
    boot = pd.concat(rows, ignore_index=True);boot.attrs["instrument_mode"] = "raw_shares"
    boot["trim_keep"] = boot.groupby("year").A.transform(lambda x: x.between(x.quantile(.05), x.quantile(.95)))
    assert len(boot) == len(d) and boot.cod_com.nunique() == d.cod_com.nunique()
    assert boot.groupby("source_commune").bootstrap_fold.nunique().max() == 1
    return boot, draws


def fit_statistic(d, settings, defs, start_nodes, return_density=False):
    density_sel = json.loads((STATE["source"] / settings["_name"] / "density_selection.json").read_text())["selected"]
    config = (tuple(density_sel["hidden"]), density_sel["components"], density_sel["steps"])
    density, exclusions = {}, []
    for fold in range(5):
        held = d.bootstrap_fold.to_numpy() == fold;train, target = d.loc[~held], d.loc[held]
        assert set(train.source_commune).isdisjoint(target.source_commune)
        pred, _ = n.fit_density_ensemble(train, target, config, True)
        if not density:
            density = {k: np.empty((len(d), v.shape[1])) for k, v in pred.items()}
        for k, v in pred.items():
            density[k][held] = v
        exclusions.append({"fold": fold, "train_sources": int(train.source_commune.nunique()),
                           "test_sources": int(target.source_commune.nunique())})
    nodes, weights = mixture_gauss(density, n.hermite_quadrature, 32);method = "32-node mixture rule"
    cn, cw = n.hermite_quadrature(density, 64)
    hidden = tuple(settings["selected"]["hidden"]);steps = settings["selected"]["steps"]
    s = b.inputs(d)[0];scale_y = max(float(np.std(b.Absorb(d).project(d.y.to_numpy()))), 1e-10)
    for attempt in range(2):
        models, errors = [], []
        for seed in settings["final_initializations"]:
            model, _ = n.train_outcome(d, nodes, weights, hidden, seed, steps);models.append(model)
            errors.append(float(np.sqrt(np.mean((n.integrate(model, s, nodes, weights) - n.integrate(model, s, cn, cw)) ** 2))))
        if max(errors) <= 1e-5 * scale_y:
            break
        if attempt == 1:
            raise ValueError(f"Bootstrap quadrature failed: {max(errors):g}")
        nodes, weights = n.quadrature(density, start_nodes);method = "adaptive Gauss-Legendre fallback"
    t, counts, _ = T.compute(models, d, defs, h.evaluate)
    if return_density:
        STATE["last_density"] = density
    return {"targets": t, "group_counts": counts, "max_quadrature_RMSE": max(errors),
            "integration_method": method, "fold_exclusions": exclusions, "trimmed_cells": int(d.trim_keep.sum())}


def one_job(job):
    name, rep, output = job;start = time.time();r = STATE["results"]
    settings = dict(r["outcomes"][name], _name=name)
    with threadpool_limits(limits=1):
        d, draws = sample_communes(STATE["data"][name], rep, r["seed"])
        result = fit_statistic(d, settings, STATE["defs"][name], r["quadrature_start_nodes"])
    rec = {"outcome": name, "replicate": rep, "seed": BOOT_SEED + rep, "compatibility_sha256": STATE["compat"],
           "commune_draws": draws, "result": result, "elapsed_seconds": time.time() - start}
    b.save_json(Path(output) / "draws" / f"{name}_{rep:04}.json", rec)
    return name, rep, result["targets"]["overall/full_panel"], rec["elapsed_seconds"]


def summarize(out, B):
    r = STATE["results"];rows, joint, draws_long = [], [], []
    headline = []
    for name, settings in r["outcomes"].items():
        recs = [json.loads((out / "draws" / f"{name}_{k:04}.json").read_text()) for k in range(B)]
        bad = [x["replicate"] for x in recs if x["compatibility_sha256"] != STATE["compat"]]
        if bad:
            raise SystemExit(f"{name}: draws {bad[:5]}... come from an incompatible model/target definition")
        point = settings["targets"];names = list(point)
        M = np.array([[x["result"]["targets"].get(k, np.nan) for k in names] for x in recs])
        np.savez_compressed(out / f"bootstrap_vectors_{name}.npz", targets=np.array(names), draws=M)
        for j, k in enumerate(names):
            row = {"outcome": name, "target": k, **T.scalar(point[k], M[:, j])};rows.append(row)
            if k in ("group/educ/high_minus_low", "group/age/high_minus_low", "year_common/2017_minus_2008"):
                headline.append(row)
        for family in sorted({k.rsplit("/", 1)[0] for k in names if k.startswith(("curve/", "year_common/", "year_observed/"))}):
            keys = [k for k in names if k.startswith(family + "/") and "minus" not in k]
            idx = [names.index(k) for k in keys]
            res = T.joint_curve([point[k] for k in keys], M[:, idx])
            joint.append({"outcome": name, "curve": family, "points": keys, **res})
        for x in recs:
            draws_long.append({"outcome": name, "replicate": x["replicate"],
                               "distinct_sources": len({c["source_commune"] for c in x["commune_draws"]}),
                               "max_quadrature_RMSE": x["result"]["max_quadrature_RMSE"]})
    table = pd.DataFrame(rows)
    adj = T.holm([row["centered_bootstrap_p"] for row in headline])
    hl = pd.DataFrame(headline).assign(holm_adjusted_p=adj)
    table.to_csv(out / "heterogeneity_inference.csv", index=False)
    hl.to_csv(out / "headline_contrasts.csv", index=False)
    b.save_json(out / "joint_curve_tests.json", joint)
    pd.DataFrame(draws_long).to_csv(out / "bootstrap_draws.csv", index=False)
    b.save_json(out / "results.json", {
        "method": "commune pairs bootstrap within original fold strata; both expanded stages refitted",
        "replicates": B, "seed": BOOT_SEED, "compatibility_sha256": STATE["compat"],
        "compatibility_parts": compatibility(STATE["source"])[1],
        "held_fixed": "architectures, mixture counts, stopping steps, initialization seeds, fold strata, "
                      "group cutoffs, curve grids, reference profiles (fixed evaluation targets)",
        "p_value": "centered bootstrap, (1 + #|e_b| >= |theta|)/(B+1); symmetric CI from the ceil(.95(B+1)) absolute error",
        "joint_tests": "studentized max simultaneous bands; flat-curve omnibus test on curve-mean-centered points",
        "multiplicity": "Holm across the declared headline family: educ high-minus-low, age high-minus-low and "
                        "common-profile 2017-minus-2008, for every outcome; all other p-values unadjusted",
        "limitations": "conditional on selection; no theorem for early-stopped neural NPIV derivatives; no "
                       "weak-IV robustness; communes independent conditional on common time shocks"})
    return hl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", choices=list(F.SPECS), default="baseline_educ")
    ap.add_argument("--source", type=Path, default=None, help="fit directory; default full_neural_heterogeneity/<spec>")
    ap.add_argument("--output", type=Path, default=None, help="default <source>/inference")
    ap.add_argument("--replicates", type=int, default=399)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check-only", action="store_true", help="identity refit + one resample, no full run")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    source = args.source or F.NEURAL / "full_neural_heterogeneity" / args.spec
    out = args.output or source / "inference";(out / "draws").mkdir(parents=True, exist_ok=True)
    setup_worker(source);start = time.time();r = STATE["results"]
    if r["spec"] != args.spec:
        raise SystemExit(f"--spec {args.spec} but {source} holds {r['spec']}")
    if args.summarize_only:
        print(summarize(out, args.replicates).to_string(index=False));return
    check = out / "identity_checks.json"
    if not check.exists() or args.check_only:
        checks = {}
        for name, settings in r["outcomes"].items():
            settings = dict(settings, _name=name)
            with threadpool_limits(limits=1):
                d, _ = sample_communes(STATE["data"][name], 0, r["seed"], identity=True)
                res = fit_statistic(d, settings, STATE["defs"][name], r["quadrature_start_nodes"], return_density=True)
            # 1. First stage: refitted cross-fitted density vs the saved point-fit density.
            saved = np.load(source / name / "density_crossfit_predictions.npz")
            orig = STATE["data"][name]
            pos = pd.MultiIndex.from_frame(orig[["cod_com", "year"]]).get_indexer(
                pd.MultiIndex.from_arrays([d.source_commune.to_numpy(), d.year.to_numpy()]))
            assert (pos >= 0).all()
            dens = STATE.pop("last_density");density_diff = {}
            for key in ["pi", "mu", "sigma"]:
                if saved[key].shape[1] != dens[key].shape[1]:
                    raise SystemExit(f"{name}: density ensemble width {dens[key].shape[1]} != saved "
                                     f"{saved[key].shape[1]} (density seeds/components not restored)")
                density_diff[key] = float(np.max(np.abs(dens[key] - saved[key][pos])))
            print(f"{name}: identity density max abs diff {density_diff}", flush=True)
            # 2. Targets.
            diffs = {k: abs(res["targets"][k] - v) for k, v in settings["targets"].items()}
            worst = max(diffs, key=diffs.get)
            checks[name] = {"max_abs_difference": diffs[worst], "worst_target": worst,
                            "density_max_abs_difference": density_diff}
            assert diffs[worst] < 1e-5, f"{name}: identity refit differs at {worst} by {diffs[worst]:g}"
            print(f"{name}: identity refit reproduces all {len(diffs)} targets (max diff {diffs[worst]:.2e})", flush=True)
        b.save_json(check, checks)
    if args.check_only:
        name = next(iter(r["outcomes"]))
        _, rep, est, sec = one_job((name, 0, str(out)))
        print(f"one resample ({name}, draw 0): full-panel AMTE {est:.5f} in {sec:.1f}s;"
              f" projected {args.replicates} x {len(r['outcomes'])} fits ~ {sec*args.replicates*len(r['outcomes'])/max(args.workers,1)/3600:.1f} h"
              f" with {args.workers} workers", flush=True)
        return
    jobs = []
    for k in range(args.replicates):
        for name in r["outcomes"]:
            path = out / "draws" / f"{name}_{k:04}.json"
            if path.exists():
                if json.loads(path.read_text()).get("compatibility_sha256") != STATE["compat"]:
                    raise SystemExit(f"{path} is from an incompatible fit; use a fresh --output")
                continue
            jobs.append((name, k, str(out)))
    print(f"Running {len(jobs)} outcome/replicate fits with {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=setup_worker, initargs=(str(source),)) as pool:
        futures = [pool.submit(one_job, job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            name, rep, est, sec = fut.result()
            if i % 15 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done; latest {name} draw {rep}: {est:.5f}; {time.time()-start:.0f}s", flush=True)
    print(summarize(out, args.replicates).to_string(index=False))


if __name__ == "__main__":
    main()
