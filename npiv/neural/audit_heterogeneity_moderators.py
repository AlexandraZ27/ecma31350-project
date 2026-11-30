"""Read-only audit of candidate age/education moderators (heterogeneity milestone 1).

Fits nothing and changes no reference result. Writes tabulations that are needed
to choose and validate the education crosswalk and the annual-vs-baseline target:

  * pooled Stata value labels for nivel / curso / termino (as stored, NOT trusted)
  * year-by-code distributions of nivel, curso, termino (all respondents and age 25+)
  * nivel x termino x year counts, special/missing-code shares by year
  * outcome-specific cell counts and education-field availability by commune-year
  * annual vs 2008-baseline respondent mean age (variance decomposition)
  * coverage/correlation of CASEN 2006 household-head education, if present

Run from the repository root:
    .venv/bin/python npiv/neural/audit_heterogeneity_moderators.py
"""
import argparse
import hashlib
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IV_PANEL = ROOT / "rep_data/Replication/data/analysis/IV_panel.dta"
CASEN06 = ROOT / "rep_data/Replication/data/intermediate/controlesCASEN06.dta"
OUTCOMES = ["pc_19", "pc_20", "vict_agreg"]
EDUC = ["nivel", "curso", "termino"]


def read(path, cols):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.read_stata(path, columns=cols, convert_categoricals=False)


def stata_labels(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pd.io.stata.StataReader(path) as r:
            var = r.variable_labels()
            vals = r.value_labels()
            # Map variable -> value-label set name via the reader's lbllist.
            names = dict(zip(r._varlist, r._lbllist))
    out = {}
    for v in EDUC:
        lbl = names.get(v, "")
        out[v] = {"variable_label": var.get(v, ""), "value_label_set": lbl,
                  "values": {str(int(k)): s for k, s in vals.get(lbl, {}).items()}}
    return out


def code_table(d, var, label):
    t = (d.groupby(["year", var], dropna=False).size().rename("n").reset_index())
    t["share_in_year"] = t.n / t.groupby("year").n.transform("sum")
    t["pooled_label"] = t[var].map(lambda x: label.get(str(int(x)), "") if pd.notna(x) else "<missing>")
    t.insert(0, "variable", var)
    return t.rename(columns={var: "code"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=HERE / "full_neural_heterogeneity" / "audit")
    ap.add_argument("--min-age", type=int, default=25, help="age restriction for attainment summaries")
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if not IV_PANEL.exists():
        raise SystemExit(f"Missing {IV_PANEL}; see root requirements.txt for the replication package")

    cols = ["cod_com", "year", "edad", "ismale"] + EDUC + OUTCOMES
    d = read(IV_PANEL, cols)
    d["cod_com"] = d.cod_com.astype(float).astype(int)
    d["year"] = d.year.astype(int)
    labels = stata_labels(IV_PANEL)
    (out / "pooled_value_labels.json").write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n")

    # 1. Year-by-code distributions (all respondents and the attainment age group).
    tabs = []
    for subset, frame in [("all_respondents", d), (f"age_{args.min_age}_plus", d[d.edad >= args.min_age])]:
        for v in EDUC:
            t = code_table(frame, v, labels[v]["values"]);t.insert(0, "subset", subset);tabs.append(t)
    codes = pd.concat(tabs, ignore_index=True)
    codes.to_csv(out / "education_codes_by_year.csv", index=False)
    for v in EDUC:
        wide = (codes[(codes.subset == "all_respondents") & (codes.variable == v)]
                .pivot_table(index=["code", "pooled_label"], columns="year", values="share_in_year", fill_value=0))
        wide.round(4).to_csv(out / f"{v}_share_by_year_wide.csv")

    # 2. Joint nivel x termino (and curso) by year: needed for completion rules.
    joint = d.groupby(["year", "nivel", "termino"], dropna=False).size().rename("n").reset_index()
    joint.to_csv(out / "nivel_x_termino_by_year.csv", index=False)
    d.groupby(["year", "nivel", "curso"], dropna=False).size().rename("n").reset_index() \
        .to_csv(out / "nivel_x_curso_by_year.csv", index=False)

    # 3. Special / likely nonresponse codes (no meaning assumed; flagged for the dictionary check).
    special = {}
    for v in EDUC:
        x = d[v]
        special[v] = d.assign(missing=x.isna(), zero=x.eq(0), code_96=x.eq(96), code_99=x.eq(99),
                              ge_90=x.ge(90)).groupby("year")[["missing", "zero", "code_96", "code_99", "ge_90"]].mean()
    pd.concat(special, names=["variable"]).round(5).to_csv(out / "special_code_shares_by_year.csv")
    # Labels containing kinder-type text, by year (the known pre/post-2015 comparability warning).
    kinder = [int(k) for k, s in labels["nivel"]["values"].items() if "kinder" in s.lower()]
    kinder_share = d.assign(k=d.nivel.isin(kinder)).groupby("year").k.mean().rename("share_pooled_kinder_label")

    # 4. Outcome-specific samples, matching panel.load_cells eligibility.
    cells = [];age_frames = {}
    for y in OUTCOMES:
        e = d.dropna(subset=["edad", "ismale", y])
        g = e.groupby(["cod_com", "year"])
        c = g.agg(respondents=(y, "size"), age=("edad", "mean")).reset_index()
        e25 = e[e.edad >= args.min_age]
        c = c.merge(e25.groupby(["cod_com", "year"]).size().rename("respondents_age_plus").reset_index(),
                    on=["cod_com", "year"], how="left", validate="one_to_one")
        for v in EDUC:
            ok = e25[v].notna() & ~e25[v].isin([96, 99])
            c = c.merge(ok.groupby([e25.cod_com, e25.year]).sum().rename(f"{v}_valid_age_plus").reset_index(),
                        on=["cod_com", "year"], how="left", validate="one_to_one")
        c.insert(0, "outcome", y);cells.append(c);age_frames[y] = c
    cells = pd.concat(cells, ignore_index=True).fillna(0)
    cells.to_csv(out / "outcome_cell_counts.csv", index=False)

    # 5. Annual vs 2008-baseline respondent mean age (outcome-specific).
    age_rows = []
    for y, c in age_frames.items():
        base = c[c.year == 2008].set_index("cod_com").age.rename("age_2008")
        c = c.join(base, on="cod_com")
        within = c.age - c.groupby("cod_com").age.transform("mean")
        age_rows.append({"outcome": y, "cells": len(c), "communes": c.cod_com.nunique(),
                         "communes_with_2008_cell": int(base.notna().sum()),
                         "sd_annual_age": float(c.age.std()), "sd_within_commune": float(within.std()),
                         "share_variance_within_commune": float(within.var() / c.age.var()),
                         "corr_annual_vs_2008": float(c[["age", "age_2008"]].corr().iloc[0, 1])})
    pd.DataFrame(age_rows).to_csv(out / "age_annual_vs_baseline.csv", index=False)

    # 6. CASEN 2006 household-head education (pre-treatment alternative), if available.
    casen = {"available": CASEN06.exists()}
    if CASEN06.exists():
        c6 = read(CASEN06, ["cod_com", "esc", "years_educ", "age"])
        c6["cod_com"] = c6.cod_com.astype(float).astype(int)
        ids = np.sort(d.cod_com.unique())
        m = pd.DataFrame({"cod_com": ids}).merge(c6, on="cod_com", how="left", validate="one_to_one")
        casen.update({"sample_communes": len(ids), "matched": int(m.years_educ.notna().sum()),
                      "unmatched_codes": m.loc[m.years_educ.isna(), "cod_com"].tolist(),
                      "describe": m[["esc", "years_educ", "age"]].describe().round(4).to_dict(),
                      "corr_esc_years_educ": float(m[["esc", "years_educ"]].corr().iloc[0, 1])})
        a08 = age_frames["pc_19"].query("year==2008").set_index("cod_com").age
        casen["corr_casen06_age_vs_enusc2008_age_pc19"] = float(m.set_index("cod_com").age.corr(a08))
        m.to_csv(out / "casen06_commune_education.csv", index=False)

    summary = {"source_sha256": hashlib.sha256(IV_PANEL.read_bytes()).hexdigest(),
               "respondent_rows": len(d), "min_age_for_attainment": args.min_age,
               "pooled_kinder_label_codes": kinder,
               "pooled_kinder_label_share_by_year": kinder_share.round(4).to_dict(),
               "outcome_cells": cells.groupby("outcome").size().to_dict(),
               "min_respondents_age_plus_per_cell": cells.groupby("outcome").respondents_age_plus.min().to_dict(),
               "casen06": casen,
               "note": "Audit only. Pooled value labels are reported for comparison and must not be used "
                       "as a cross-year crosswalk without the year-specific ENUSC dictionaries."}
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps({k: summary[k] for k in ["respondent_rows", "pooled_kinder_label_share_by_year",
                                              "outcome_cells"]}, indent=2, default=str))
    print(f"Audit written to {out}")


if __name__ == "__main__":
    main()
