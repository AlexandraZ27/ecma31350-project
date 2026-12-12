"""Check whether the paper's 2008 shares for the three Marga Marga municipalities
omit their 2002 census base.

The census files use the pre-2010 municipality codes (Quilpue 5106, Limache 5505,
Villa Alemana 5108), while the permit records and the ENUSC sample use the codes
adopted in 2010 (5801, 5802, 5804). If IV_1.do merges the census onto the permits
by code without recoding, these municipalities' 2008 stocks contain permits only.

For each municipality, the script rebuilds the paper's 2008 shares for its 11
countries in two ways and compares them with share2008_* in enusc_IV.dta:
  (a) permits only, no census base   -> what the paper would get if the merge failed
  (b) census base (old code) + permits -> what the paper intended
A non-Marga-Marga municipality is included as a control; there (b) should match.

Usage (from the project root):
    python -I dataset_construction/check_marga_marga.py
    python -I dataset_construction/check_marga_marga.py --rep-root rep_data/Replication
"""
import argparse, os, sys
import numpy as np
import pandas as pd

PAPER = {"hai": "haiti", "per": "peru", "col": "colombia", "ven": "venezuela",
         "bol": "bolivia", "arg": "argentina", "ecu": "ecuador", "eeuu": "estados unidos",
         "esp": "espana", "chi": "china", "bra": "brasil"}
MARGA = {5801: (5106, "Quilpue"), 5802: (5505, "Limache"), 5804: (5108, "Villa Alemana")}
TOL = 1e-5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep-root", default="rep_data/Replication")
    ap.add_argument("--control", type=int, default=None,
                    help="non-Marga-Marga municipality to use as a control (default: first in sample)")
    args = ap.parse_args()
    d = os.path.join(args.rep_root, "data")

    iv = pd.read_stata(os.path.join(d, "analysis", "enusc_IV.dta"), convert_categoricals=False)
    iv["cod_com"] = iv["cod_com"].astype(int)
    census = pd.read_stata(os.path.join(d, "intermediate", "CensoInmigr2002.dta"),
                           convert_categoricals=False)
    census["cod_com"] = census["cod_com"].astype(int)
    perm = pd.read_stata(os.path.join(d, "raw", "immigration_Correciones.dta"),
                         columns=["cat_pais", "cod_com", "comuna", "year", "doc"],
                         convert_categoricals=False)
    perm = perm[~((perm["comuna"] == "florida") & (perm["cod_com"] == 8404))]
    perm = perm[perm["cod_com"] != 96]
    perm["cod_com"] = perm["cod_com"].astype(int)
    perm["code"] = perm["cat_pais"].astype(str).map({v: k for k, v in PAPER.items()})
    p08 = perm[perm["year"] <= 2008]

    # 1. Which codes appear in each file
    print("1. Municipality codes present in each file (old / new):")
    for new, (old, name) in MARGA.items():
        def has(df):
            s = set(df["cod_com"])
            return f"{'old' if old in s else '---'} / {'new' if new in s else '---'}"
        print(f"   {name:14s} {old}/{new}:  census {has(census)}   permits {has(perm)}   "
              f"ENUSC sample {has(iv)}")

    # 2. Rebuild shares both ways and compare with the published values
    def shares(m, census_code):
        flows = p08[p08["cod_com"] == m]
        out = {}
        crow = census[census["cod_com"] == census_code] if census_code is not None else None
        c_imm = float(crow["imm"].sum()) if crow is not None and len(crow) else 0.0
        stock = c_imm + len(flows)
        for c in PAPER:
            c_n = float(crow[f"imm_{c}"].sum()) if crow is not None and len(crow) else 0.0
            out[c] = (c_n + (flows["code"] == c).sum()) / stock if stock else np.nan
        return out, c_imm, len(flows)

    sample = set(iv["cod_com"])
    control = args.control or next(m for m in sorted(sample) if m not in MARGA)
    cases = [(m, old, name) for m, (old, name) in MARGA.items() if m in sample]
    cases.append((control, control, f"control {control}"))

    print("\n2. Max |rebuilt - published| over the 11 shares (match if < 1e-5):")
    print(f"   {'municipality':20s} {'census residents':>16s} {'permits <= 2008':>16s} "
          f"{'(a) no census':>14s} {'(b) with census':>16s}   verdict")
    verdicts = {}
    for m, census_code, name in cases:
        pub = iv.loc[iv["cod_com"] == m, [f"share2008_{c}" for c in PAPER]].iloc[0].to_numpy(float)
        a, _, nperm = shares(m, None)
        b, c_imm, _ = shares(m, census_code)
        da = np.nanmax(np.abs(np.array(list(a.values())) - pub))
        db = np.nanmax(np.abs(np.array(list(b.values())) - pub))
        if da < TOL and db >= TOL:
            v = "published shares OMIT the census base"
        elif db < TOL and da >= TOL:
            v = "published shares INCLUDE the census base"
        elif da < TOL and db < TOL:
            v = "indistinguishable (census base too small)"
        else:
            v = "matches neither: check the construction"
        verdicts[name] = v
        print(f"   {name:20s} {c_imm:16,.0f} {nperm:16,d} {da:14.2e} {db:16.2e}   {v}")

    marga = [v for k, v in verdicts.items() if not k.startswith("control")]
    print("\nConclusion:")
    if marga and all("OMIT" in v for v in marga) and "INCLUDE" in verdicts[f"control {control}"]:
        print("   Confirmed: the paper's 2008 shares for the Marga Marga municipalities omit "
              "their 2002 census base,\n   while the control municipality includes it.")
    else:
        print("   Not confirmed as stated; see the verdicts above.")


if __name__ == "__main__":
    main()
