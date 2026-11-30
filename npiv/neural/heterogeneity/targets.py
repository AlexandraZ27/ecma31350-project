"""Prespecified heterogeneous average marginal treatment effects (AMTEs).

Everything here is defined once on the original sample (`define`) and then held
fixed as an evaluation target: group cutoffs, curve grid values and reference
profiles. `compute` evaluates the same ordered target vector for the point fit and
for every bootstrap refit, so paired contrasts use identical resamples.

The derivative is always d g / d A in original A = log(1+r) units, averaged with
equal cell weights. Age/education comparisons are immigration slopes at different
moderator values, not effects of changing age or education.
"""
from collections import OrderedDict
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.stats import norm

GROUPS = ["low", "mid", "high"]
CURVE_PERCENTILES = [10, 30, 50, 70, 90]
MIN_REFERENCE_PROFILES = 30


def _cell_derivatives(models, s, evaluate):
    return np.mean([evaluate(model, s)[1] for model in models], axis=0)


def _terciles(values):
    return [float(np.quantile(values, 1 / 3)), float(np.quantile(values, 2 / 3))]


def _in_hull(points, candidates, tol=1e-9):
    """Convex-hull membership from the hull's facet inequalities A x + b <= 0.

    Coordinates are standardized by the bin's own mean/SD first (hull membership
    is affine invariant). Avoids Delaunay.find_simplex, whose directed walk can
    stall on near-degenerate triangulations (e.g. moderators constant within commune).
    """
    mu = points.mean(axis=0);sd = np.maximum(points.std(axis=0), 1e-12)
    hull = ConvexHull((points - mu) / sd)
    x = (candidates - mu) / sd
    return np.all(x @ hull.equations[:, :-1].T + hull.equations[:, -1] <= tol, axis=1)


def _support(candidates, bins):
    """Keep candidate rows inside every bin's marginal 5-95% box and convex hull."""
    keep = np.ones(len(candidates), bool)
    for points in bins:
        lo, hi = np.quantile(points, [.05, .95], axis=0)
        keep &= np.all((candidates >= lo) & (candidates <= hi), axis=1)
        keep &= _in_hull(points, candidates)
    return keep


def define(d, moderators, controls):
    """moderators: {'age': {'column': 'age', 'kind': 'annual'},
                    'educ': {'column': 'educ_sec_2008', 'kind': 'baseline'}}"""
    continuous = ["A", *controls]
    defs = {"moderators": {}, "continuous": continuous, "years": sorted(int(y) for y in d.year.unique()),
            "curve_percentiles": CURVE_PERCENTILES, "min_reference_profiles": MIN_REFERENCE_PROFILES}
    for name, spec in moderators.items():
        col, kind = spec["column"], spec["kind"]
        if kind == "baseline":
            per_commune = d.groupby("cod_com")[col].agg(["min", "max"])
            assert np.allclose(per_commune["min"], per_commune["max"]), f"{col} is not constant within commune"
            unit_values = d.groupby("cod_com")[col].first().to_numpy(float)
            cutoffs = {"all": _terciles(unit_values)}
        elif kind == "annual":
            unit_values = d[col].to_numpy(float)
            cutoffs = {str(y): _terciles(d.loc[d.year == y, col]) for y in defs["years"]}
        else:
            raise ValueError(kind)
        grid = [float(np.percentile(unit_values, p)) for p in CURVE_PERCENTILES]
        edges = np.percentile(unit_values, [0, 20, 40, 60, 80, 100])
        others = [c for c in continuous if c != col]
        cand = d[others].to_numpy(float)
        bins = []
        for j in range(5):
            lo, hi = edges[j], edges[j + 1]
            m = (d[col] >= lo) & ((d[col] <= hi) if j == 4 else (d[col] < hi))
            bins.append(d.loc[m, others].to_numpy(float))
        keep = _support(cand, bins)
        profiles = d.loc[keep, ["cod_com", "year", *continuous]].rename(
            columns={"cod_com": "source_commune", "year": "source_year"}).reset_index(drop=True)
        defs["moderators"][name] = {"column": col, "kind": kind, "group_cutoffs": cutoffs,
            "group_rule": ("terciles over the 101 communes" if kind == "baseline" else
                           "within-year terciles over that year's cells"),
            "grid": grid, "grid_bins_edges": edges.tolist(), "support_dimensions": others,
            "reference_profiles": profiles.to_dict(orient="list"), "reference_count": int(keep.sum()),
            "curve_supported": bool(keep.sum() >= MIN_REFERENCE_PROFILES)}
    # Year curve: same profiles in every year, support over all continuous coordinates.
    cand = d[continuous].to_numpy(float)
    keep = _support(cand, [d.loc[d.year == y, continuous].to_numpy(float) for y in defs["years"]])
    profiles = d.loc[keep, ["cod_com", "year", *continuous]].rename(
        columns={"cod_com": "source_commune", "year": "source_year"}).reset_index(drop=True)
    defs["year_curve"] = {"support_dimensions": continuous, "reference_profiles": profiles.to_dict(orient="list"),
                          "reference_count": int(keep.sum()),
                          "curve_supported": bool(keep.sum() >= MIN_REFERENCE_PROFILES)}
    return defs


def assign_groups(d, mod):
    col = mod["column"];v = d[col].to_numpy(float)
    if mod["kind"] == "baseline":
        c1, c2 = mod["group_cutoffs"]["all"];c1 = np.full(len(d), c1);c2 = np.full(len(d), c2)
    else:
        cut = mod["group_cutoffs"]
        c1 = np.array([cut[str(int(y))][0] for y in d.year]);c2 = np.array([cut[str(int(y))][1] for y in d.year])
    return np.where(v <= c1, "low", np.where(v <= c2, "mid", "high"))


def _mean(x, mask):
    return float(x[mask].mean()) if mask.any() else float("nan")


def compute(models, d, defs, evaluate):
    """Ordered target vector plus group counts for one fitted model set and sample."""
    controls = defs["continuous"][1:]
    s = d[["A", *controls, "year"]].to_numpy(float)
    deriv = _cell_derivatives(models, s, evaluate)
    trim = d.trim_keep.to_numpy(bool);year = d.year.to_numpy()
    unit = (d.source_commune if "source_commune" in d.columns else d.cod_com).to_numpy()
    t = OrderedDict();counts = {}
    t["overall/full_panel"] = float(deriv.mean());t["overall/trimmed"] = _mean(deriv, trim)
    for y in defs["years"]:
        t[f"year_observed/{y}"] = _mean(deriv, year == y)
    t["year_observed/2017_minus_2008"] = t["year_observed/2017"] - t["year_observed/2008"]
    yc = defs["year_curve"]
    if yc["curve_supported"]:
        prof = pd.DataFrame(yc["reference_profiles"])
        base = prof[defs["continuous"]].to_numpy(float)
        for y in defs["years"]:
            t[f"year_common/{y}"] = float(_cell_derivatives(models, np.column_stack([base, np.full(len(base), y)]), evaluate).mean())
        t["year_common/2017_minus_2008"] = t["year_common/2017"] - t["year_common/2008"]
    for name, mod in defs["moderators"].items():
        g = assign_groups(d, mod)
        for k in GROUPS:
            m = g == k
            t[f"group/{name}/{k}"] = _mean(deriv, m)
            counts[f"{name}/{k}"] = {"cells": int(m.sum()), "communes": int(len(np.unique(unit[m])))}
        t[f"group/{name}/high_minus_low"] = t[f"group/{name}/high"] - t[f"group/{name}/low"]
        for k in GROUPS:
            t[f"group_trimmed/{name}/{k}"] = _mean(deriv, (g == k) & trim)
        t[f"group_trimmed/{name}/high_minus_low"] = t[f"group_trimmed/{name}/high"] - t[f"group_trimmed/{name}/low"]
        for k in GROUPS:
            for y in defs["years"]:
                t[f"group_year/{name}/{k}/{y}"] = _mean(deriv, (g == k) & (year == y))
        if mod["curve_supported"]:
            prof = pd.DataFrame(mod["reference_profiles"])
            col = mod["column"];idx = defs["continuous"].index(col)
            base = prof[defs["continuous"]].to_numpy(float)
            for p, value in zip(defs["curve_percentiles"], mod["grid"]):
                x = base.copy();x[:, idx] = value
                t[f"curve/{name}/p{p}"] = float(_cell_derivatives(
                    models, np.column_stack([x, prof.source_year.to_numpy(float)]), evaluate).mean())
            t[f"curve/{name}/p90_minus_p10"] = t[f"curve/{name}/p90"] - t[f"curve/{name}/p10"]
    return t, counts, deriv


# ------------------------------------------------------------------ inference

def scalar(point, values):
    """Same definitions as the baseline memo (centered bootstrap)."""
    values = np.asarray(values, float);ok = np.isfinite(values);v = values[ok];B = len(v)
    se = float(v.std(ddof=1));e = v - point
    crit = float(np.sort(np.abs(e))[min(B - 1, int(np.ceil(.95 * (B + 1))) - 1)])
    lo, hi = np.quantile(e, [.025, .975])
    return {"point_estimate": point, "bootstrap_SE": se,
            "centered_bootstrap_p": float((1 + np.count_nonzero(np.abs(e) >= abs(point))) / (B + 1)),
            "normal_Wald_p": float(2 * norm.sf(abs(point / se))) if se > 0 else float(point == 0),
            "symmetric_CI_low": point - crit, "symmetric_CI_high": point + crit,
            "basic_CI_low": float(point - hi), "basic_CI_high": float(point - lo),
            "bootstrap_mean_shift": float(v.mean() - point), "valid_replicates": B,
            "failed_or_empty_replicates": int((~ok).sum())}


def joint_curve(point, draws):
    """Simultaneous 95% band (studentized max) and omnibus test of a flat curve."""
    point = np.asarray(point, float);draws = np.asarray(draws, float)
    draws = draws[np.all(np.isfinite(draws), axis=1)];B = len(draws)
    k = min(B - 1, int(np.ceil(.95 * (B + 1))) - 1)
    se = draws.std(axis=0, ddof=1)
    crit = float(np.sort(np.max(np.abs(draws - point) / se, axis=1))[k])
    delta = point - point.mean();dd = draws - draws.mean(axis=1, keepdims=True)
    sed = dd.std(axis=0, ddof=1)
    stat = float(np.max(np.abs(delta) / sed))
    null = np.max(np.abs(dd - delta) / sed, axis=1)
    return {"simultaneous_critical_value": crit, "band_low": (point - crit * se).tolist(),
            "band_high": (point + crit * se).tolist(), "flat_curve_max_t": stat,
            "flat_curve_centered_p": float((1 + np.count_nonzero(null >= stat)) / (B + 1)),
            "replicates": B}


def holm(pvalues):
    p = np.asarray(pvalues, float);order = np.argsort(p);m = len(p)
    adj = np.empty(m);running = 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (m - rank) * p[i]));adj[i] = running
    return adj
