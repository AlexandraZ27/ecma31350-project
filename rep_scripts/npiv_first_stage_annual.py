"""First stages with annual commune moderators and fixed 2008 origin shares.

Run: python3 rep_scripts/npiv_first_stage_annual.py
Uses the NPIV sample/controls and the existing KP calculation. Outputs are kept
separate from the baseline-2008 exercise. Does not edit any presentation or fit
a second-stage model.
"""
import argparse
import hashlib
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import linalg
from threadpoolctl import threadpool_limits

from npiv_first_stage import ROOT, kp_wald_f, validate
from panel import DATA, SHARES, SHIFTS, load_cells, save_json

TERMS = ["immigration", "immigration_x_time", "immigration_x_annual_age",
         "immigration_x_annual_education"]
OUT = ROOT / "rep_results/npiv_first_stage_annual"


def annual_cells(outcome):
    c, meta = load_cells(outcome)
    required = ["cod_com", "year", "edad", "ismale", "lnrate_stock_imm",
                "imm_instr", outcome] + SHARES + SHIFTS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UnicodeWarning)
        d = pd.read_stata(DATA, columns=required+["nivel", "termino"],
                         convert_categoricals=False).dropna(subset=required)
    assert len(d) == meta["eligible_respondents"]
    d["cod_com"] = d.cod_com.astype(int)
    d["year"] = d.year.astype(int)
    old, new = d.year.le(2014), d.year.ge(2015)
    secondary = pd.Series(np.nan, index=d.index)
    # Verified against every annual questionnaire. See sources/manifest.json:
    # education codes are on PDF p.2 in 2008-2015 and p.4 in 2016-2017.
    below = (old & d.nivel.isin([0, 1, 2])) | (new & d.nivel.isin([0, 1, 2, 3, 4]))
    secondary.loc[below] = 0.0
    sec = ((old & d.nivel.isin([3, 4, 5, 6])) |
           (new & d.nivel.isin([5, 6, 7, 8]))) & d.termino.isin([1, 2])
    secondary.loc[sec] = d.loc[sec, "termino"].eq(1).astype(float)
    tertiary = (old & d.nivel.between(7, 12)) | (new & d.nivel.between(9, 13))
    secondary.loc[tertiary] = 1.0
    # Differential education / unknown / missing codes do not identify the
    # secondary-completion threshold and are excluded from this denominator.
    d["secondary_completed"] = secondary.where(d.edad.ge(25))
    grouped = d.groupby(["cod_com", "year"], observed=True, sort=True)
    m = grouped.agg(education=("secondary_completed", "mean"),
        education_valid_count=("secondary_completed", "count"),
        education_age_eligible_count=("edad", lambda s: int(s.ge(25).sum())),
        check_age=("edad", "mean"), check_male=("ismale", "mean"),
        check_count=(outcome, "size")).reset_index()
    m["education"] *= 100
    m["education_missing_count"] = m.education_age_eligible_count-m.education_valid_count
    c = c.merge(m, on=["cod_com", "year"], validate="one_to_one", sort=False)
    assert np.allclose(c.age, c.check_age, rtol=0, atol=1e-12)
    assert np.allclose(c.male_share, c.check_male, rtol=0, atol=1e-12)
    assert np.array_equal(c.respondents, c.check_count)
    assert len(c) == 1010 and c.education.notna().all() and c.education_valid_count.gt(0).all()
    c = c.drop(columns=["check_age", "check_male", "check_count"])
    audit = d.assign(age25plus=d.edad.ge(25)).groupby("year").agg(
        sample_respondents=(outcome, "size"), age25plus=("age25plus", "sum"),
        education_valid=("secondary_completed", "count"))
    audit["education_missing"] = audit.age25plus-audit.education_valid
    return c, meta, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcome", default="pc_19", choices=["pc_19", "pc_20", "vict_agreg"])
    args = parser.parse_args()
    out = OUT / args.outcome
    out.mkdir(parents=True, exist_ok=True)
    c, meta, audit = annual_cells(args.outcome)
    centers = {"year": 2012.5, "age_years": float(c.age.mean()),
               "education_percentage_points": float(c.education.mean())}
    c["age_centered_per10"] = (c.age-centers["age_years"])/10
    c["education_centered_per10pp"] = (c.education-centers["education_percentage_points"])/10
    W = np.column_stack([np.ones(len(c)), c[["age", "male_share"]],
                         pd.get_dummies(c.year, drop_first=True, dtype=float)])
    controls = ["constant", "annual_mean_age", "annual_male_share"] + [f"year_{y}" for y in sorted(c.year.unique())[1:]]
    Z = c[SHARES].to_numpy(float)
    D = np.column_stack([c.A, c.A*(c.year-centers["year"]),
                         c.A*c.age_centered_per10, c.A*c.education_centered_per10pp])
    X = np.column_stack([W, Z])
    coefficients = linalg.lstsq(X, D)[0]
    fitted = X @ coefficients
    residual = D-fitted
    restricted = D-W @ linalg.lstsq(W, D)[0]
    assert np.isfinite(fitted).all()
    result = kp_wald_f(D, Z, W, c.cod_com.to_numpy())
    result.update(sample=args.outcome, moderator_timing="annual commune-year values")
    verification = validate(D, Z, W, c.cod_com.to_numpy(), result["kleibergen_paap_rk_wald_f"])
    saved = pd.read_csv(ROOT / f"npiv/neural/full_neural/{args.outcome}/cells_primary.csv")
    columns = ["cod_com", "year", "A", "age", "male_share"]+SHARES
    assert np.allclose(c[columns], saved[columns], rtol=0, atol=1e-12)
    share_range = c.groupby("cod_com")[SHARES].max()-c.groupby("cod_com")[SHARES].min()
    assert share_range.to_numpy().max() == 0
    distinct = c.groupby("cod_com")[["age", "male_share", "education"]].nunique().min()
    assert distinct.gt(1).all()
    verification.update(matches_saved_npiv_cells=True,
        max_within_commune_share_range=float(share_range.to_numpy().max()),
        minimum_distinct_annual_values_per_commune=distinct.to_dict())
    # Annual education is the moderator; retain the NPIV additive control set
    # (age, male share, year) so the comparison changes interaction definitions.
    fit = pd.DataFrame({"term": TERMS,
        "partial_r2": 1-(residual**2).sum(axis=0)/(restricted**2).sum(axis=0)})
    fit.to_csv(out / "fit.csv", index=False)
    predictions = c[["cod_com", "year"]].copy()
    for j, term in enumerate(TERMS):
        predictions[term] = D[:, j]
        predictions[f"fitted_{term}"] = fitted[:, j]
        predictions[f"residual_{term}"] = residual[:, j]
    predictions.to_csv(out / "first_stage_predictions.csv", index=False)
    pd.DataFrame(coefficients, index=controls+SHARES, columns=TERMS).rename_axis("regressor").to_csv(out / "first_stage_coefficients.csv")
    c[["cod_com", "year", "A", "age", "male_share", "education", "respondents",
       "education_valid_count", "education_missing_count", "age_centered_per10",
       "education_centered_per10pp"]+SHARES].to_csv(out / "first_stage_inputs.csv", index=False)
    audit.to_csv(out / "education_audit.csv")
    save_json(out / "weak_instrument_diagnostic.json", result)
    save_json(out / "validation.json", verification)
    save_json(out / "specification.json", {"analysis": "first stages only", "sample": meta,
        "cell_weighting": "equal", "controls": controls, "instruments": SHARES,
        "endogenous_terms": TERMS, "centers": centers,
        "age_moderator": "Annual cell mean age, same complete-case respondents as the NPIV outcome sample",
        "education_moderator": "Annual percent completing secondary or more among sample respondents age 25+; unknown/differential levels excluded from denominator",
        "education_additive_control": False,
        "education_additive_control_note": "Retains the original NPIV controls; education enters the endogenous interaction only",
        "education_crosswalk": {"2008-2014": {"below_secondary": [0,1,2], "secondary_requires_termino_1": [3,4,5,6], "tertiary": [7,8,9,10,11,12]},
                                "2015-2017": {"below_secondary": [0,1,2,3,4], "secondary_requires_termino_1": [5,6,7,8], "tertiary": [9,10,11,12,13]}},
        "education_sources": "../sources/manifest.json",
        "instrument_timing": "2008 values, constant within commune",
        "commune_fixed_effects": False,
        "commune_fixed_effect_note": "Raw shares would be absorbed; matches NPIV first-stage inputs",
        "source_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "kp_helper_sha256": hashlib.sha256((ROOT / "rep_scripts/npiv_first_stage.py").read_bytes()).hexdigest()})
    lines = ["ANNUAL-MODERATOR FIRST-STAGE SYSTEM", "",
        f"Commune-clustered Kleibergen-Paap rk Wald F = {result['kleibergen_paap_rk_wald_f']:.6f}",
        "Four endogenous terms: immigration; immigration x time; immigration x annual mean age; immigration x annual education.",
        "Eleven raw origin shares remain fixed at 2008 values.",
        "Additive controls: annual mean age, annual male share, year indicators, and constant.",
        f"NPIV sample: {args.outcome}; 1,010 equally weighted commune-year cells, 101 communes, 2008-2017.",
        "Age and education are computed within the same outcome-specific complete-case sample as NPIV.",
        "Education: secondary completion or higher among respondents age 25+; codes harmonized separately for 2008-2014 and 2015-2017.",
        "Commune fixed effects omitted because they absorb the time-invariant shares.",
        "Only first stages fitted. The presentation and baseline-2008 results are not modified.", "",
        fit.to_string(index=False), "",
        "Reproduce: python3 rep_scripts/npiv_first_stage_annual.py --outcome "+args.outcome]
    (out / "report.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
