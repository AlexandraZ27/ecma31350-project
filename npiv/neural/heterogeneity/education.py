"""Year-specific ENUSC education crosswalk and commune-year education moderators.

The pooled Stata labels on `nivel` are valid only for 2015-2017. In 2008-2014 the
codes follow a different numbering. The crosswalk below was inferred from the
moderator audit (full_neural_heterogeneity/audit): each pre-2015 code was matched
to the 2015+ level whose last-grade (`curso`) and completion (`termino`) profile it
reproduces, e.g. pre-2015 code 4 and post-2015 code 7 (Media tecnico-profesional)
both have 67% at 4th grade and 13% at 5th grade. It is NOT taken from the official
INE dictionaries; confirm against them when available.

The measure is deliberately coarse: share of respondents aged 25+ who completed
secondary education or more. It does not depend on the codes whose exact meaning
is uncertain (pre-2015 codes 1, 7 and 8 are all either below secondary or tertiary).
Mean years of schooling would depend on them and is not built here.
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NEURAL = HERE.parent
DATA = NEURAL.parents[1] / "rep_data/Replication/data/analysis/IV_panel.dta"
FIRST_NEW_CODING_YEAR = 2015
MIN_AGE = 25
NONE, BASIC, SECONDARY, TERTIARY = 0, 1, 2, 3
LEVEL_NAMES = {NONE: "none_or_preschool", BASIC: "basic", SECONDARY: "secondary", TERTIARY: "tertiary"}
MISSING_CODES = {96, 99}  # "Sin dato" / "Nivel ignorado": always missing, never zero schooling

# code -> (harmonized level, description, evidence). Pre-2015 descriptions are inferred.
CROSSWALK_PRE2015 = {
    0: (NONE, "never attended", "curso 0 for 97%; termino No"),
    1: (NONE, "uncertain: preschool or special education (n~15)", "mostly curso 1; termino No 87%"),
    2: (BASIC, "basica + primaria/preparatoria (merged)", "curso up to 8, peaks at 8 and 6, like post 3+4"),
    3: (SECONDARY, "media cientifico-humanista", "curso up to 4, 62% at 4, like post 5"),
    4: (SECONDARY, "media tecnico-profesional", "67% at 4, 13% at 5, identical to post 7"),
    5: (SECONDARY, "humanidades (old system)", "curso up to 6, 44% at 6, like post 6"),
    6: (SECONDARY, "tecnica comercial/industrial/normalista (old system)", "curso up to 7, 31% at 6, like post 8"),
    7: (TERTIARY, "tecnico nivel superior (split code A)", "curso up to 4, like post 9"),
    8: (TERTIARY, "tecnico nivel superior (split code B)", "curso up to 5, like post 9"),
    9: (TERTIARY, "profesional", "peaks at 5th year (45%), like post 10 (51%)"),
    10: (TERTIARY, "postitulo", "44/56% years 1/2, like post 11 (43/56%)"),
    11: (TERTIARY, "magister", "20/80% years 1/2, like post 12 (16/83%)"),
    12: (TERTIARY, "doctorado", "years 1-5 evenly, like post 13"),
}
CROSSWALK_POST2015 = {
    0: (NONE, "nunca asistio", "pooled label"), 1: (NONE, "sala cuna / jardin", "pooled label"),
    2: (NONE, "prekinder/kinder", "pooled label"), 90: (NONE, "educacion diferencial", "pooled label"),
    3: (BASIC, "basica", "pooled label"), 4: (BASIC, "primaria o preparatoria", "pooled label"),
    5: (SECONDARY, "media cientifico-humanista", "pooled label"),
    6: (SECONDARY, "humanidades (sistema antiguo)", "pooled label"),
    7: (SECONDARY, "media tecnico profesional", "pooled label"),
    8: (SECONDARY, "tecnica comercial/industrial/normalista (sistema antiguo)", "pooled label"),
    9: (TERTIARY, "tecnico de nivel superior", "pooled label"), 10: (TERTIARY, "profesional", "pooled label"),
    11: (TERTIARY, "postitulo", "pooled label"), 12: (TERTIARY, "magister", "pooled label"),
    13: (TERTIARY, "doctorado/postdoctorado", "pooled label"),
}


def harmonized_level(nivel, year):
    """Vectorized nivel -> harmonized level (float; NaN for missing/unmapped)."""
    nivel = np.asarray(nivel, float);year = np.asarray(year)
    out = np.full(len(nivel), np.nan)
    for table, era in [(CROSSWALK_PRE2015, year < FIRST_NEW_CODING_YEAR), (CROSSWALK_POST2015, year >= FIRST_NEW_CODING_YEAR)]:
        for code, (level, _, _) in table.items():
            out[era & (nivel == code)] = level
    return out


def completed_secondary_or_more(nivel, termino, year):
    """1 if tertiary, or secondary with termino==1; 0 if below secondary or
    incomplete secondary; NaN if level or (for secondary) completion is missing."""
    level = harmonized_level(nivel, year);termino = np.asarray(termino, float)
    out = np.full(len(level), np.nan)
    out[level == TERTIARY] = 1
    out[(level == NONE) | (level == BASIC)] = 0
    sec = level == SECONDARY
    out[sec & (termino == 1)] = 1
    out[sec & (termino == 2)] = 0
    return out


def codebook():
    rows = []
    for era, table in [("2008-2014", CROSSWALK_PRE2015), ("2015-2017", CROSSWALK_POST2015)]:
        for code, (level, desc, evidence) in table.items():
            rows.append({"years": era, "nivel_code": code, "harmonized_level": LEVEL_NAMES[level],
                         "description": desc, "evidence": evidence})
    for code in sorted(MISSING_CODES):
        rows.append({"years": "all", "nivel_code": code, "harmonized_level": "missing",
                     "description": "sin dato / ignorado", "evidence": "pooled label"})
    return pd.DataFrame(rows)


def respondent_frame(outcome, path=DATA):
    """Respondents eligible for the outcome cell means, with education fields.

    Eligibility repeats panel.load_cells exactly (same required columns), so the
    education measure is aggregated over the same respondents as the outcome.
    Missing education does NOT remove anyone from the outcome sample.
    """
    import panel as b
    required = ["cod_com", "year", "edad", "ismale", "lnrate_stock_imm", "imm_instr", outcome] + b.SHARES + b.SHIFTS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = pd.read_stata(path, columns=required + ["nivel", "termino"], convert_categoricals=False)
    d = d.dropna(subset=required).copy()
    d["cod_com"] = d.cod_com.astype(float).astype(int);d["year"] = d.year.astype(int)
    return d


def build_moderators(outcome, path=DATA, min_age=MIN_AGE):
    """Commune-year education moderators for one outcome sample.

    Returns one row per (cod_com, year):
      educ_sec        annual share of eligible respondents aged min_age+ with completed secondary or more
      educ_sec_2008   the commune's 2008 value, carried to every year (baseline moderator)
      plus denominators and missingness counts.
    """
    d = respondent_frame(outcome, path)
    unmapped = d.nivel.notna() & ~d.nivel.isin(MISSING_CODES) & np.isnan(harmonized_level(d.nivel, d.year))
    if unmapped.any():
        bad = d.loc[unmapped].groupby(["year", "nivel"]).size()
        raise ValueError(f"nivel codes outside the crosswalk:\n{bad}")
    d["sec_plus"] = completed_secondary_or_more(d.nivel, d.termino, d.year)
    adults = d[d.edad >= min_age]
    g = adults.groupby(["cod_com", "year"])
    cells = g.agg(educ_respondents_age_plus=("sec_plus", "size"),
                  educ_valid=("sec_plus", lambda s: int(s.notna().sum())),
                  educ_sec=("sec_plus", "mean")).reset_index()
    cells["educ_missing"] = cells.educ_respondents_age_plus - cells.educ_valid
    keys = d[["cod_com", "year"]].drop_duplicates()
    cells = keys.merge(cells, on=["cod_com", "year"], how="left", validate="one_to_one")
    if cells.educ_sec.isna().any():
        raise ValueError(f"{int(cells.educ_sec.isna().sum())} cells have no valid adult education record")
    base = cells.loc[cells.year == 2008].set_index("cod_com").educ_sec.rename("educ_sec_2008")
    if len(base) != cells.cod_com.nunique():
        raise ValueError("Some communes have no 2008 cell for the baseline education moderator")
    cells = cells.join(base, on="cod_com")
    cells.insert(0, "outcome", outcome)
    national = (d[d.edad >= min_age].groupby("year").sec_plus.mean()).rename("national_share_age_plus")
    return cells.sort_values(["cod_com", "year"]).reset_index(drop=True), national


def write_moderator_files(out, outcomes, path=DATA):
    out.mkdir(parents=True, exist_ok=True)
    codebook().to_csv(out / "education_codebook.csv", index=False)
    frames, series, audit = [], {}, {}
    for outcome in outcomes:
        cells, national = build_moderators(outcome, path)
        frames.append(cells);series[outcome] = national
        jumps = national.diff().abs()
        audit[outcome] = {"cells": len(cells), "communes": int(cells.cod_com.nunique()),
                          "min_valid_per_cell": int(cells.educ_valid.min()),
                          "cells_under_30_valid": int((cells.educ_valid < 30).sum()),
                          "total_missing_age_plus": int(cells.educ_missing.sum()),
                          "national_share_by_year": national.round(5).to_dict(),
                          "largest_year_to_year_change": float(jumps.max()),
                          "year_of_largest_change": int(jumps.idxmax()),
                          "change_2014_to_2015": float(national.loc[2015] - national.loc[2014])}
    pd.concat(frames, ignore_index=True).to_csv(out / "education_moderators.csv", index=False)
    pd.DataFrame(series).to_csv(out / "education_national_series.csv")
    (out / "education_audit.json").write_text(json.dumps(
        {"measure": f"share of eligible respondents aged {MIN_AGE}+ with completed secondary or more",
         "crosswalk_source": "inferred from curso/termino profiles in the moderator audit; confirm with INE dictionaries",
         "missing_codes": sorted(MISSING_CODES), "outcomes": audit}, indent=2) + "\n")
    return audit
