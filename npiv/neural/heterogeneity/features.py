"""Named-feature versions of the fixed positional slices in the baseline modules.

The baseline modules assume continuous response inputs [A, age, male_share] and
density controls [age, male_share]. Rather than editing them (which would change
the reference helper hashes), `install(controls)` replaces the five positional
functions at runtime with versions driven by an ordered control list:

    response inputs s = [A, *controls, year]
    density inputs  v = [11 raw shares, *controls, year]

`baseline_equivalence_check` verifies that, with controls=['age','male_share'],
every replacement returns exactly what the original function returns.
"""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
NEURAL = HERE.parent
if str(NEURAL) not in sys.path:
    sys.path.insert(0, str(NEURAL))
import panel as b  # noqa: E402
import outcome_network as h  # noqa: E402
import run_full_neural as n  # noqa: E402

BASELINE_CONTROLS = ["age", "male_share"]
ORIGINAL = {"inputs": b.inputs, "scaling": h.scaling, "context": h.context,
            "continuous_inputs": n.continuous_inputs}
SPECS = {
    # Primary: annual age (as in the current fit), 2008 baseline education carried forward.
    "baseline_educ": ["age", "male_share", "educ_sec_2008"],
    # Secondary: contemporaneous (annual) education.
    "annual_educ": ["age", "male_share", "educ_sec"],
}
_STATE = {"controls": None}


def controls():
    if _STATE["controls"] is None:
        raise RuntimeError("features.install(controls) has not been called")
    return list(_STATE["controls"])


def inputs(d):
    if d.attrs.get("instrument_mode", "raw_shares") != "raw_shares":
        raise ValueError("The retained neural specification uses eleven raw shares")
    c = controls()
    missing = [x for x in c if x not in d.columns]
    if missing:
        raise KeyError(f"Missing control columns {missing}")
    return (d[["A", *c, "year"]].to_numpy(float), d[b.SHARES + c + ["year"]].to_numpy(float))


def scaling(d):
    s = inputs(d)[0];k = s.shape[1] - 1
    return {"mean": s[:, :k].mean(axis=0), "sd": np.maximum(s[:, :k].std(axis=0), 1e-10),
            "years": np.sort(d.year.unique()).astype(float)}


def context(s, scale):
    year = (s[:, -1, None] == scale["years"][None, :]).astype(float)
    if not np.all(year.sum(axis=1) == 1):
        raise ValueError("Unknown year category")
    k = len(scale["mean"])
    if s.shape[1] != k + 1:
        raise ValueError(f"Response input has {s.shape[1]} columns; model expects {k + 1}")
    return np.column_stack([(s[:, 1:k] - scale["mean"][1:]) / scale["sd"][1:], year])


def continuous_inputs(d, with_shares):
    v = inputs(d)[1]
    return v[:, :-1] if with_shares else v[:, len(b.SHARES):-1]


def install(control_list):
    _STATE["controls"] = list(control_list)
    b.inputs = inputs;h.scaling = scaling;h.context = context
    n.continuous_inputs = continuous_inputs


def manifest(d, control_list):
    years = sorted(int(y) for y in d.year.unique())
    response = ["A", *control_list] + [f"year_{y}" for y in years]
    with_shares = b.SHARES + list(control_list) + [f"year_{y}" for y in years]
    without = list(control_list) + [f"year_{y}" for y in years]
    m = {"controls": list(control_list), "response_inputs": response,
         "density_inputs_with_shares": with_shares, "density_inputs_without_shares": without,
         "counts": {"response": len(response), "density_with_shares": len(with_shares),
                    "density_without_shares": len(without)},
         "derivative_with_respect_to": "A = lnrate_stock_imm = log(1 + immigrants per 10,000), original units"}
    m["sha256"] = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()
    return m


def baseline_equivalence_check(d):
    """New generic functions must reproduce the originals on the baseline features."""
    previous = _STATE["controls"]
    install(BASELINE_CONTROLS)
    try:
        for a, c in zip(ORIGINAL["inputs"](d), inputs(d)):
            assert np.array_equal(a, c)
        so, sn = ORIGINAL["scaling"](d), scaling(d)
        assert all(np.array_equal(so[k], sn[k]) for k in so)
        s = inputs(d)[0]
        assert np.array_equal(ORIGINAL["context"](s, so), context(s, sn))
        for w in (True, False):
            assert np.array_equal(ORIGINAL["continuous_inputs"](d, w), continuous_inputs(d, w))
    finally:
        if previous is not None:
            install(previous)
    return {"generic_feature_functions_match_baseline_originals": True}
