"""Robustness check: choose the IV first stage (instrument dictionary and Lasso penalty)
by the approximate-MSE criterion of Ma, Navjeevan and Salahub (2026, arXiv:2609.07033,
"Choosing the Dictionary and Penalty for IV-LASSO"), instead of the BCCH plug-in.

The criterion ranks a prespecified list of first-stage candidates c = (dictionary Z_c,
penalty lambda_c) by the second-order AMSE of the resulting IV-LASSO estimator. With a
fixed set of exogenous controls W partialled out (their Appendix G; n = N - q),

    S_c = [ sig2_eps * ||g_c||^2 / n  +  sig_ev^2 * (d_c^2 + d_c) / n ] / h_c^2,

where g_c is the Lasso-fitted instrument, h_c = g_c'x / n, d_c the effective dimension
(rank of the selected instruments) and (sig2_eps, sig_ev) are estimated from the
residuals of a pilot IV estimate. The selected candidate minimizes S_c. The estimator is
IV-LASSO: beta_c = g_c'y / g_c'x, using the (shrunken) Lasso fitted value as the single
instrument. This differs from the post-Lasso 2SLS used in triple_selection_iv.py.

The theory requires the same, fixed control set for every candidate. We therefore hold
the controls fixed and do NOT re-run triple selection inside the comparison:
  controls "paper": intercept, age, hombre (the paper's specification; fixed ex ante)
  controls "main":  intercept + the union X_1 u X_2 u X_3 selected by triple selection in
                    the main specification (expanded_2008_primary, plug-in lambda), per
                    outcome, exactly as in triple_selection_iv.py.

Candidates (2008-based dictionaries, which share the paper's exclusion restriction):
  bartik    the paper's index, least-squares first stage (lambda = 0; Donald-Newey case)
  paper11   the paper's 11 shares: lambda = 0 (2SLS on all 11) and the penalty grid
  primary   35 primary-tier 2008 shares: penalty grid
  broad     68 broad-tier 2008 shares: penalty grid
Penalty grid: lambda = kappa * lambda_BCCH, kappa = 2^a, a = -6, -5.5, ..., 2, where
lambda_BCCH = 1.1 sigma_v Phi^{-1}(1 - gamma/(2p)) / sqrt(n), gamma = 0.1/log(max(p, n)),
in the paper's normalization (1/2n) RSS + lambda ||pi||_1 with unit-norm columns, and
sigma_v estimated by the homoskedastic BCCH iteration. Candidates whose Lasso solution
violates the KKT conditions by more than 1e-3 lambda are dropped (as in the paper).

Pilot: 2SLS with the Bartik index and the same controls (prespecified, just-identified,
not tuned on the data). As a sensitivity check we also use the IV-LASSO estimate at the
BCCH plug-in on the primary dictionary. (The paper's alternative pilot, the candidate
with the largest h_c, is close to OLS at n = 101, which forces sig_ev to ~0 and makes the
criterion ignore complexity; we report how often that would change the choice.)

Inference reported for the selected estimator: HC0 SE treating the fitted instrument as
fixed (first-order valid under strong identification; Ma et al. 2026, Section 3.3). No
Anderson-Rubin test is reported, because the fitted instrument is a function of the
endogenous variable.

Usage (from the project root, after python -I dataset_construction/build_datasets.py):
    python -I rep_scripts/triple_selection_amse.py data rep_results     # a few seconds
    python -I rep_scripts/triple_selection_amse.py --selftest           # simulated data
Outputs: rep_results/triple_selection_amse_{output.txt,results.csv,candidates.csv}
Requires: numpy, pandas, scipy, scikit-learn; imports helpers from triple_selection_iv.py.
"""
import argparse, os, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Lasso

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from triple_selection_iv import (TABLES, ENDOG, BARTIK, PAPER_CONTROLS, SEED,  # noqa: E402
                                 residualize, independent_cols, rlasso, select_controls,
                                 load, clean_pool)

warnings.filterwarnings("ignore")

KAPPA = 2.0 ** np.arange(-6, 2.01, 0.5)          # multiples of the BCCH plug-in
DICTS = [("bartik", "bartik"), ("paper11", "paper11_2008"),
         ("primary", "expanded_2008_primary"), ("broad", "expanded_2008_broad")]
MAIN_DICT = "primary"
KKT_TOL = 1e-3


# --------------------------------------------------------------------------------------
# First-stage candidates in residualized coordinates (Ma et al. 2026, Appendix G)
# --------------------------------------------------------------------------------------
def prepare_dictionary(Z, C):
    """Partial the controls C out of the dictionary, drop annihilated columns, and scale
    each column to ||z_j||^2 / n = 1 with n = N - rank(C)."""
    N = Z.shape[0]; q = np.linalg.matrix_rank(C); n = N - q
    Zt = residualize(Z, C)
    nrm = np.sqrt((Zt ** 2).sum(axis=0) / n)
    keep = nrm > 1e-8 * np.maximum(np.sqrt((Z ** 2).sum(axis=0) / N), 1e-300)
    return Zt[:, keep] / nrm[keep], n


def lasso_fit(Zt, xt, lam, n):
    """argmin (1/2n)||x - Z pi||^2 + lam ||pi||_1 (residualized data, N rows).
    scikit-learn uses 1/(2N), so alpha = lam * n / N."""
    N, p = Zt.shape
    if lam == 0:
        pi = np.linalg.lstsq(Zt, xt, rcond=None)[0]
        return pi, Zt @ pi
    m = Lasso(alpha=lam * n / N, fit_intercept=False, tol=1e-12, max_iter=200000)
    m.fit(Zt, xt)
    return m.coef_, Zt @ m.coef_


def kkt_violation(Zt, xt, pi, g, lam, n):
    """Largest violation of the Lasso KKT conditions, relative to lam."""
    if lam == 0:
        return 0.0
    grad = Zt.T @ (xt - g) / n
    act = pi != 0
    v_act = np.abs(grad[act] - lam * np.sign(pi[act])).max() if act.any() else 0.0
    v_ina = np.maximum(np.abs(grad[~act]) - lam, 0).max() if (~act).any() else 0.0
    return max(v_act, v_ina) / lam


def effective_dimension(Zt, pi):
    """Rank of the selected dictionary columns (equals the rank of the equicorrelation
    set when the solution is unique; Ma et al. 2026, eq. 2.8 and Appendix H.1)."""
    s = pi != 0
    return int(np.linalg.matrix_rank(Zt[:, s])) if s.any() else 0


def bcch_homoskedastic_lambda(Zt, xt, n, c=1.1, num_iter=15, tol=1e-5):
    """BCCH plug-in in the paper's normalization with sigma_v estimated by the usual
    iteration (initial residuals from OLS on the 5 most correlated columns)."""
    p = Zt.shape[1]
    gamma = 0.1 / np.log(max(p, n))
    q = stats.norm.ppf(1 - gamma / (2 * p))
    corr = np.abs(Zt.T @ xt) / np.sqrt((Zt ** 2).sum(0) * (xt @ xt))
    top = np.argsort(-corr)[:min(5, p)]
    e = xt - Zt[:, top] @ np.linalg.lstsq(Zt[:, top], xt, rcond=None)[0]
    s = np.sqrt(e @ e / n)
    for _ in range(num_iter):
        lam = c * s * q / np.sqrt(n)
        pi, _ = lasso_fit(Zt, xt, lam, n)
        sel = pi != 0
        e = xt - Zt[:, sel] @ np.linalg.lstsq(Zt[:, sel], xt, rcond=None)[0] if sel.any() else xt
        s_new = np.sqrt(e @ e / n)
        if abs(s_new - s) < tol:
            s = s_new
            break
        s = s_new
    return c * s * q / np.sqrt(n), s


def build_candidates(dicts, C, d):
    """All first-stage candidates for one control set (they do not depend on y).
    dicts: list of (name, Z). Returns a list of dicts with the fitted instrument."""
    xt = residualize(d, C)
    cands = []
    for name, Z in dicts:
        Zt, n = prepare_dictionary(Z, C)
        if Zt.shape[1] == 0:
            continue
        grid = []
        if Zt.shape[1] == 1:
            grid = [(0.0, np.nan)]
        else:
            lam_b, _ = bcch_homoskedastic_lambda(Zt, xt, n)
            if name == "paper11":
                grid.append((0.0, np.nan))
            grid += [(k * lam_b, k) for k in KAPPA]
        for lam, kappa in grid:
            pi, g = lasso_fit(Zt, xt, lam, n)
            viol = kkt_violation(Zt, xt, pi, g, lam, n)
            dd = effective_dimension(Zt, pi)
            h = g @ xt / n
            # KKT identity: h = ||g||^2/n + lam ||pi||_1 (Ma et al. 2026, Section 3.3)
            kkt_id = abs(h - (g @ g / n + lam * np.abs(pi).sum()))
            cands.append(dict(dictionary=name, p=Zt.shape[1], lam=lam, kappa=kappa,
                              d=dd, h=h, g=g, n=n, kkt_viol=viol, kkt_identity=kkt_id,
                              selected=pi != 0, pi=pi))
    return cands, xt


def criterion(cands, xt, yt, pilot_beta):
    """Feasible criterion (G.10) for every candidate given the pilot."""
    n = cands[0]["n"]
    u = yt - pilot_beta * xt
    s2e, sev = u @ u / n, u @ xt / n
    out = []
    for c in cands:
        if c["h"] <= 0 or not np.isfinite(c["h"]) or c["kkt_viol"] > KKT_TOL:
            S = np.inf
        else:
            S = (s2e * (c["g"] @ c["g"]) / n + sev ** 2 * (c["d"] ** 2 + c["d"]) / n) / c["h"] ** 2
        out.append(S)
    return np.array(out), s2e, sev


def iv_lasso(g, xt, yt):
    """beta = g'y / g'x with HC0 SE (instrument treated as fixed; controls partialled)."""
    den = g @ xt
    if den == 0:
        return np.nan, np.nan
    b = (g @ yt) / den
    e = yt - b * xt
    return b, np.sqrt(np.sum(g ** 2 * e ** 2)) / abs(den)


def pick(S):
    """argmin with ties broken by the smallest index (Ma et al. 2026, Section 3.3)."""
    return int(np.flatnonzero(S == S.min())[0]) if np.isfinite(S).any() else None


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def run(args):
    lines = []
    def out(s=""):
        print(s); lines.append(s)

    cs, G = load(args.data_dir, args.groups)
    n_obs = len(cs)
    outcomes = sum(TABLES.values(), [])
    Xpool = clean_pool(cs, G["controls"]["pretreatment_pool"], out)
    X = Xpool.to_numpy(float)
    d = cs[ENDOG].to_numpy(float)
    ones = np.ones((n_obs, 1))
    names = {}
    dicts = []
    for key, grp in DICTS:
        cols = [BARTIK] if grp == "bartik" else list(G["instruments"][grp])
        names[key] = cols
        dicts.append((key, cs[cols].to_numpy(float)))
    zb = cs[[BARTIK]].to_numpy(float)

    out(f"\nAMSE first-stage choice (Ma, Navjeevan & Salahub 2026), N = {n_obs}")
    out(f"Candidates: bartik (lambda = 0); paper11 (lambda = 0 and grid); primary, broad "
        f"(grid). Grid: kappa x BCCH plug-in, kappa = 2^a, a = -6..2 by 0.5 "
        f"({len(KAPPA)} values). KKT tolerance {KKT_TOL} x lambda.")

    # Main-specification control sets (identical to triple_selection_iv.py, spec 'primary')
    Zp = cs[list(G["instruments"]["expanded_2008_primary"])].to_numpy(float)
    base = select_controls(None, d, Zp, X, None, select_instruments=True, z_step="dhat")
    Xr = residualize(X, ones)
    main_C = {}
    for y_name in outcomes:
        y = cs[y_name].to_numpy(float)
        s2 = rlasso(Xr, residualize(y, ones))
        S = base["step1"] | s2 | base["step3"]
        Xs = X[:, S]
        Xs = Xs[:, independent_cols(Xs, ones)] if S.any() else Xs
        main_C[y_name] = np.column_stack([ones, Xs])

    paper_C = np.column_stack([ones, cs[PAPER_CONTROLS].to_numpy(float)])
    control_sets = {"paper": {y: paper_C for y in outcomes}, "main": main_C}

    rows, cand_rows = [], []
    cache = {}
    for cset, Cmap in control_sets.items():
        out(f"\n=== Controls: {cset} ===")
        hdr = (f"{'outcome':18s} {'q':>3s} {'selected':>10s} {'kappa':>7s} {'d':>3s} "
               f"{'IV-LASSO':>9s} {'(SE)':>7s} | {'BCCH-primary':>12s} {'(SE)':>7s} {'d':>3s} | "
               f"{'pilot':>7s} {'rho_hat':>7s} {'alt pilot sel.':>16s}")
        out(hdr)
        for y_name in outcomes:
            C = Cmap[y_name]
            ck = (cset, C.shape[1], hash(C.tobytes()))
            if ck not in cache:
                cache[ck] = build_candidates(dicts, C, d)
            cands, xt = cache[ck]
            yt = residualize(cs[y_name].to_numpy(float), C)
            n = cands[0]["n"]
            # pilot: Bartik 2SLS with the same controls
            gb = residualize(zb, C)[:, 0]
            pilot = (gb @ yt) / (gb @ xt)
            S, s2e, sev = criterion(cands, xt, yt, pilot)
            j = pick(S)
            c = cands[j]
            b, se = iv_lasso(c["g"], xt, yt)
            # comparison: BCCH plug-in (kappa = 1) on the primary dictionary, IV-LASSO
            jb = next(i for i, cc in enumerate(cands)
                      if cc["dictionary"] == MAIN_DICT and cc["kappa"] == 1.0)
            bb, seb = iv_lasso(cands[jb]["g"], xt, yt) if cands[jb]["d"] > 0 else (np.nan, np.nan)
            # sensitivity: pilot = BCCH-primary IV-LASSO; and the max-h pilot of the paper
            S_alt, _, _ = criterion(cands, xt, yt, bb if np.isfinite(bb) else pilot)
            j_alt = pick(S_alt)
            hs = np.array([cc["h"] if cc["kkt_viol"] <= KKT_TOL else -np.inf for cc in cands])
            jmax = int(np.flatnonzero(hs == hs.max())[0])
            pilot_h, _ = iv_lasso(cands[jmax]["g"], xt, yt)
            S_h, _, sev_h = criterion(cands, xt, yt, pilot_h)
            j_h = pick(S_h)
            vres = xt - c["g"]
            rho = sev / np.sqrt(s2e * (vres @ vres / n)) if vres @ vres > 0 else np.nan
            sel_names = [names[c["dictionary"]][k] for k in np.flatnonzero(c["selected"])] \
                if c["dictionary"] != "bartik" else [BARTIK]
            lab = lambda cc: f"{cc['dictionary']}@{'LS' if cc['lam'] == 0 else format(cc['kappa'], 'g')}"
            rows.append(dict(controls=cset, outcome=y_name, q=C.shape[1], n=n,
                             pilot=pilot, sig2_eps=s2e, sig_ev=sev, rho_hat=rho,
                             sel_dictionary=c["dictionary"], sel_kappa=c["kappa"],
                             sel_lambda=c["lam"], sel_d=c["d"], sel_S=S[j],
                             coef=b, se=se, p=2 * stats.norm.sf(abs(b / se)),
                             sel_instruments=";".join(sel_names),
                             bcch_primary_coef=bb, bcch_primary_se=seb,
                             bcch_primary_d=cands[jb]["d"],
                             alt_pilot_choice=lab(cands[j_alt]),
                             maxh_pilot=pilot_h, maxh_pilot_sig_ev=sev_h,
                             maxh_pilot_choice=lab(cands[j_h])))
            for i, cc in enumerate(cands):
                bi, sei = iv_lasso(cc["g"], xt, yt) if cc["d"] > 0 else (np.nan, np.nan)
                cand_rows.append(dict(controls=cset, outcome=y_name, dictionary=cc["dictionary"],
                                      p=cc["p"], kappa=cc["kappa"], lam=cc["lam"], d=cc["d"],
                                      h=cc["h"], S=S[i], coef=bi, se=sei,
                                      kkt_viol=cc["kkt_viol"], chosen=(i == j)))
            out(f"{y_name[2:]:18s} {C.shape[1]:3d} {c['dictionary']:>10s} "
                f"{('LS' if c['lam'] == 0 else format(c['kappa'], '.3g')):>7s} {c['d']:3d} "
                f"{b:9.2f} ({se:5.2f}) | {bb:12.2f} ({seb:5.2f}) {cands[jb]['d']:3d} | "
                f"{pilot:7.2f} {rho:7.2f} {lab(cands[j_alt]):>16s}")

    res = pd.DataFrame(rows)
    cand = pd.DataFrame(cand_rows)
    out("\n=== Summary ===")
    for cset in control_sets:
        r = res[res.controls == cset]
        out(f"Controls {cset}: selected dictionary counts "
            f"{r.sel_dictionary.value_counts().to_dict()}; median d {r.sel_d.median():.0f} "
            f"(range {r.sel_d.min()}-{r.sel_d.max()}); kappa among penalized choices: "
            f"{sorted(r.sel_kappa.dropna().unique().round(3).tolist())}")
        same = (r.alt_pilot_choice == r.sel_dictionary + "@" + r.sel_kappa.apply(
            lambda k: "LS" if np.isnan(k) else format(k, "g"))).mean()
        out(f"  alternative pilot (BCCH-primary IV-LASSO) gives the same choice for "
            f"{same:.0%} of outcomes; max-h pilot: median |sig_ev| "
            f"{r.maxh_pilot_sig_ev.abs().median():.3f} vs {r.sig_ev.abs().median():.3f} with "
            f"the Bartik pilot")
    out(f"Numerical checks: max KKT violation among retained candidates "
        f"{cand.loc[cand.kkt_viol <= KKT_TOL, 'kkt_viol'].max():.2e} (x lambda); "
        f"candidates dropped for KKT violations: {(cand.kkt_viol > KKT_TOL).sum()}; "
        f"max |h - (||g||^2/n + lam||pi||_1)| = "
        f"{max(cc['kkt_identity'] for v in cache.values() for cc in v[0]):.2e}")
    out("Notes: IV-LASSO uses the Lasso-fitted first stage as a single instrument; SEs are "
        "HC0 treating it as fixed. BCCH-primary is the same estimator at the plug-in "
        "penalty on the 35 primary shares. Pilot: Bartik 2SLS with the same controls. "
        "rho_hat: implied corr(eps, v) at the selected candidate. 'alt pilot sel.': choice "
        "when the pilot is BCCH-primary IV-LASSO.")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "triple_selection_amse_output.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    res.to_csv(os.path.join(args.out_dir, "triple_selection_amse_results.csv"),
               index=False, float_format="%.6g")
    cand.to_csv(os.path.join(args.out_dir, "triple_selection_amse_candidates.csv"),
                index=False, float_format="%.6g")


# --------------------------------------------------------------------------------------
# Self-test on simulated data
# --------------------------------------------------------------------------------------
def selftest(reps):
    rng = np.random.default_rng(SEED)
    n, p, k = 101, 35, 6
    # 1. Mechanics: KKT, KKT identity, FWL equivalence of IV-LASSO with controls
    W = np.column_stack([np.ones(n), rng.standard_normal((n, 3))])
    Z = rng.standard_normal((n, p))
    pi0 = np.zeros(p); pi0[:k] = 0.6
    v = rng.standard_normal(n)
    eps = 0.5 * v + np.sqrt(0.75) * rng.standard_normal(n)
    x = Z @ pi0 + W @ np.array([1, .5, 0, 0]) + v
    y = 1.0 * x + W @ np.array([0, 0, .5, 0]) + eps
    cands, xt = build_candidates([("toy", Z)], W, x)
    yt = residualize(y, W)
    c = cands[len(cands) // 2]
    print(f"KKT violation {c['kkt_viol']:.2e} (x lambda); KKT identity error "
          f"{c['kkt_identity']:.2e}; d = {c['d']}")
    g_full = c["g"]                                  # residualized fitted instrument
    Xf = np.column_stack([x, W]); Zf = np.column_stack([g_full, W])
    bf = np.linalg.solve(Zf.T @ Xf, Zf.T @ y)[0]
    print(f"IV-LASSO via FWL {iv_lasso(g_full, xt, yt)[0]:.8f} vs full IV with controls "
          f"{bf:.8f}")
    if not reps:
        return
    # 2. Monte Carlo: the criterion should choose simpler first stages as endogeneity rises
    print(f"\nMonte Carlo, {reps} draws per rho, n = {n}, p = {p}, {k} relevant instruments")
    for rho in (0.1, 0.5, 0.9):
        ds, err, err_b = [], [], []
        for _ in range(reps):
            Z = rng.standard_normal((n, p))
            v = rng.standard_normal(n)
            eps = rho * v + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
            x = Z @ pi0 + v
            y = x + eps
            Wc = np.ones((n, 1))
            cands, xt = build_candidates([("toy", Z)], Wc, x)
            yt = residualize(y, Wc)
            # pilot: BCCH plug-in IV-LASSO; if it selects nothing, the next lighter penalty
            ok = [i for i, cc in enumerate(cands) if cc["kappa"] <= 1.0 and cc["d"] > 0]
            jb = max(ok, key=lambda i: cands[i]["kappa"])
            pilot = iv_lasso(cands[jb]["g"], xt, yt)[0]
            S, _, _ = criterion(cands, xt, yt, pilot)
            j = pick(S)
            ds.append(cands[j]["d"])
            err.append(n * (iv_lasso(cands[j]["g"], xt, yt)[0] - 1) ** 2)
            err_b.append(n * (pilot - 1) ** 2)
        print(f"  rho = {rho:.1f}: mean selected d {np.mean(ds):5.1f}; risk n(b-1)^2: "
              f"criterion {np.mean(err):.3f}, IV-LASSO at plug-in {np.mean(err_b):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", nargs="?", default="data")
    ap.add_argument("out_dir", nargs="?", default="rep_results")
    ap.add_argument("--groups", default="docs/variable_groups.json")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-reps", type=int, default=200)
    args = ap.parse_args()
    if args.selftest:
        selftest(args.selftest_reps)
    else:
        run(args)


if __name__ == "__main__":
    main()
