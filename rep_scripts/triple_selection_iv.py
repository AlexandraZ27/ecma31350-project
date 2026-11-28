"""Triple-selection post-Lasso IV versions of Tables VI-IX in Ajzenman, Dominguez &
Undurraga (2023, AEJ: Applied), "Immigration, Crime, and Crime (Mis)Perceptions".

The paper instruments the 2008-2017 change in immigration with a single Bartik index
and controls only for municipal age and gender. Here both the instruments (2008
nationality shares) and the controls (the pre-treatment pool) are chosen by Lasso,
following Chernozhukov, Hansen and Spindler (2015, "CHS") in the union-of-selections
form specified in docs/memo_instruments_controls.md, section 3:

  0. Partial the intercept and any forced-in controls F out of everything (FWL), so
     they are never penalized.
  1. First stage: Lasso of d on (Z, X), both penalized. Keep the selected shares Z_S
     and controls X_1; form the post-Lasso fitted value dhat.
     (For the single Bartik instrument, Z is left unpenalized and only X is selected.)
  2. Outcome: Lasso of y on X. Keep X_2. This is the only outcome-specific step.
  3. Fitted value: Lasso of dhat on X. Keep X_3. Because the shares are not randomly
     assigned, controls that predict the instrument-driven part of d must be kept;
     step 1 tends to miss them, since Z itself soaks up their predictive power.
  4. Unpenalized 2SLS of y on d, F and X_1 u X_2 u X_3, instrumenting d with Z_S.

Lasso is used only to choose variables. The coefficient and its SE come from the
final 2SLS, which treats the selected sets as fixed (valid under approximate
sparsity; see Belloni, Chernozhukov and Hansen 2014).

Penalty: the plug-in rule of Belloni, Chen, Chernozhukov and Hansen (2012) with
heteroskedasticity-robust loadings, following hdm::rlasso defaults (c = 1.1,
gamma = 0.1/log n, up to 15 loading iterations). In hdm's normalization the objective
is (1/n) RSS + (lambda/n) sum_j psi_j |b_j|; scikit-learn's Lasso minimizes
(1/2n) RSS + alpha ||b||_1, so we pass alpha = lambda/(2n) and divide each column by
its loading psi_j.

Inference: IV coefficients use HC0 robust SEs and normal p-values, matching the paper
(Stata ivreg2, robust) and rep_scripts/replicate.py; the first-stage F uses HC1, which
reproduces the paper's F = 17.35. Also reported: Hansen J (when over-identified), the
weak-instrument-robust Anderson-Rubin (AR) test of beta = 0 and AR confidence set, SEs
clustered by region, and a wild cluster bootstrap (Webb weights, 15 regions) p-value
for the AR test of beta = 0, which is robust to both weak instruments and few clusters.

Usage (from the project root, after python -I dataset_construction/build_datasets.py):
    python -I rep_scripts/triple_selection_iv.py data rep_results
    python -I rep_scripts/triple_selection_iv.py data rep_results --quick    # main spec only
    python -I rep_scripts/triple_selection_iv.py --selftest                  # simulated data

Outputs: rep_results/triple_selection_output.txt, triple_selection_results.csv (one row
per specification x outcome) and triple_selection_selected.csv (every selected variable,
by specification, outcome and step; semicolon-separated).

Built-in check: the "paper" specification (Bartik + age, hombre, no selection) should
reproduce Table VI, 18.61 (6.79) for del_problema3, with first-stage F = 17.35.

Requires: numpy, pandas, scipy, scikit-learn (and pyarrow to read the .parquet files).
"""
import argparse, json, os, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Lasso

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------------
# Configuration (names as in docs/variable_groups.json and data/cross_section.parquet)
# --------------------------------------------------------------------------------------
ENDOG = "deltaimm"                    # paper's endogenous variable (2002 base: 13 countries)
ENDOG_ROBUST = "d_lnrate_stock_imm"   # all-foreign-born base (memo section 3, robustness)
BARTIK = "deltaimm_instr"
PAPER_CONTROLS = ["age", "hombre"]    # CASEN 2006 household-head means (see memo)
C06_DUPLICATES = ["x_c06_age", "x_c06_hombre"]   # drop when age/hombre are forced in
MAX_MISSING = 0.15                    # memo: drop pool variables missing for > 15%
CLUSTER = "region"                    # 15 regions
B_WILD = 999                          # wild cluster bootstrap draws
SEED = 31350

TABLES = {
    "VI": ["d_del_problema3", "d_del_afecta3", "d_del_calvida3", "d_del_inseg5",
           "d_del_vict", "d_pc_19"],
    "VII": ["d_del_tend_barrio", "d_del_tend_com", "d_del_tend_pais"],
    "VIII": ["d_Index_Vivienda", "d_Index_Vecinos", "d_del_arma", "d_pc_20"],
    "IX": ["d_vict_hurto", "d_vict_robosorpr", "d_vict_robovehi", "d_vict_roboviv",
           "d_vict_lesiones", "d_vict_roboviolent", "d_vict_agreg"],
}

# Specifications (memo section 3). inst: instrument group in variable_groups.json, or
# "bartik" for the paper's index alone. select_x = False: no control selection.
SPECS = [
    dict(key="paper", label="Paper: Bartik, age + hombre, no selection",
         inst="bartik", forced=PAPER_CONTROLS, select_x=False),
    dict(key="bartik_ts", label="Bartik, controls selected",
         inst="bartik", forced=[]),
    dict(key="paper11", label="TS: paper11_2008 (11 shares)",
         inst="paper11_2008", forced=[]),
    dict(key="primary", label="TS: expanded_2008_primary (main)",
         inst="expanded_2008_primary", forced=[]),
    dict(key="primary_forced", label="TS: primary, age + hombre forced",
         inst="expanded_2008_primary", forced=PAPER_CONTROLS, drop=C06_DUPLICATES),
    dict(key="broad", label="TS: expanded_2008_broad (68 shares)",
         inst="expanded_2008_broad", forced=[]),
    dict(key="primary2002", label="TS: expanded_2002_primary",
         inst="expanded_2002_primary", forced=[]),
    # sensitivity of the main specification
    dict(key="primary_lam0.5", label="TS: primary, 0.5 x plug-in lambda",
         inst="expanded_2008_primary", forced=[], lambda_mult=0.5),
    dict(key="primary_lam2", label="TS: primary, 2 x plug-in lambda",
         inst="expanded_2008_primary", forced=[], lambda_mult=2.0),
    dict(key="primary_lnrate", label=f"TS: primary, endogenous {ENDOG_ROBUST}",
         inst="expanded_2008_primary", forced=[], endog=ENDOG_ROBUST),
]
QUICK = {"paper", "bartik_ts", "primary"}


# --------------------------------------------------------------------------------------
# Linear algebra helpers
# --------------------------------------------------------------------------------------
def residualize(v, W):
    """Residuals from regressing v (vector or matrix) on W (Frisch-Waugh-Lovell)."""
    return v - W @ np.linalg.lstsq(W, v, rcond=None)[0]


def independent_cols(M, base, tol=1e-8):
    """Indices of columns of M that are linearly independent of each other and of base,
    scanning left to right (relative tolerance on the residual norm)."""
    keep, B = [], base
    for j in range(M.shape[1]):
        r = residualize(M[:, j], B)
        if np.linalg.norm(r) > tol * max(np.linalg.norm(M[:, j]), 1e-300):
            keep.append(j)
            B = np.column_stack([B, M[:, j]])
    return keep


def meat(H, e, cluster=None):
    """sum_i e_i^2 h_i h_i' (heteroskedastic) or sum_g s_g s_g', s_g = sum_{i in g} h_i e_i."""
    He = H * e[:, None]
    if cluster is None:
        return He.T @ He
    S = pd.DataFrame(He).groupby(cluster).sum().to_numpy()
    return S.T @ S


def vcov_scale(n, k, hc, cluster=None):
    """hc=0: no adjustment (ivreg2, robust); hc=1: n/(n-k) (reg, robust);
    cluster: G/(G-1) (n-1)/(n-k), as in Stata's reg, cluster()."""
    if cluster is not None:
        G = len(np.unique(cluster))
        return G / (G - 1) * (n - 1) / (n - k)
    return n / (n - k) if hc == 1 else 1.0


def tsls(y, X, Z, hc=0, cluster=None):
    """2SLS of y on X using instruments Z (Z includes the exogenous controls).
    With Z = X this is OLS. Returns b, V, residuals."""
    Xh = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]          # first-stage fitted values
    A = np.linalg.inv(Xh.T @ X)
    b = A @ (Xh.T @ y)
    e = y - X @ b
    V = A @ meat(Xh, e, cluster) @ A.T * vcov_scale(len(y), X.shape[1], hc, cluster)
    return b, V, e


def wald(b, V, idx):
    bi = b[idx]
    return float(bi @ np.linalg.solve(V[np.ix_(idx, idx)], bi))


def first_stage_stats(d, Zs, W):
    """Robust (HC1) first-stage Wald F for the excluded instruments Zs, and partial R^2."""
    X = np.column_stack([Zs, W])
    b, V, _ = tsls(d, X, X, hc=1)
    q = Zs.shape[1]
    F = wald(b, V, list(range(q))) / q
    dt, Zt = residualize(d, W), residualize(Zs, W)
    fit = Zt @ np.linalg.lstsq(Zt, dt, rcond=None)[0]
    return F, 1 - ((dt - fit) @ (dt - fit)) / (dt @ dt)


def hansen_j(y, d, Zs, C, e):
    """Hansen J at two-step efficient GMM for the excluded instruments Zs, with the
    exogenous controls C partialled out first (FWL): moments (1/n) sum z~_i e_i, weight
    S^{-1}, S = (1/n) sum e_i^2 z~_i z~_i', with e the 2SLS residuals (unchanged by
    partialling). Working with the L x L matrix S avoids inverting the full
    (L + k) x (L + k) one, which is numerically singular when a selected control is a
    single-municipality dummy (its residual is exactly zero). df = L - 1."""
    n = len(y)
    yt, dt, Zt = residualize(y, C), residualize(d, C), residualize(Zs, C)
    Si = np.linalg.inv(meat(Zt, e) / n)
    Zd, Zy = Zt.T @ dt, Zt.T @ yt
    b = (Zd @ Si @ Zy) / (Zd @ Si @ Zd)
    g = Zt.T @ (yt - dt * b) / n
    J = float(n * g @ Si @ g)
    df = Zs.shape[1] - 1
    return J, df, stats.chi2.sf(J, df)


def anderson_rubin(y, d, Zs, W, b_hat, se_hat, level=0.95, n_grid=4001, width=20):
    """AR test of beta = 0 and AR confidence set by inversion over a grid. For each b0,
    regress y - b0 d on (Zs, W) and test that the Zs coefficients are zero with an HC0
    Wald statistic (chi2, L df). The statistic is a ratio of quadratics in b0, so the
    whole grid is computed from three meat matrices."""
    Q = np.column_stack([Zs, W]); L = Zs.shape[1]; idx = np.arange(L)
    A = np.linalg.inv(Q.T @ Q)
    by, bd = A @ (Q.T @ y), A @ (Q.T @ d)
    ey, ed = y - Q @ by, d - Q @ bd
    Az = A[idx, :]
    Myy, Myd, Mdd = [Az @ ((Q * (a * c)[:, None]).T @ Q) @ Az.T
                     for a, c in ((ey, ey), (ey, ed), (ed, ed))]
    def stat(b0):
        bz = by[idx] - b0 * bd[idx]
        return float(bz @ np.linalg.solve(Myy - 2 * b0 * Myd + b0 ** 2 * Mdd, bz))
    crit = stats.chi2.ppf(level, L)
    p0 = stats.chi2.sf(stat(0.0), L)
    grid = b_hat + se_hat * np.linspace(-width, width, n_grid)
    acc = np.array([stat(b0) <= crit for b0 in grid])
    if not acc.any():
        return p0, np.nan, np.nan, "empty"
    shape = "bounded"
    if acc[0] or acc[-1]:
        shape = "unbounded?"
    elif np.count_nonzero(np.diff(acc.astype(int)) == 1) > 1:   # more than one interval
        shape = "disjoint"
    return p0, grid[acc].min(), grid[acc].max(), shape


def wild_cluster_ar_p(y, Zs, W, cluster, B=B_WILD, seed=SEED):
    """Wild cluster bootstrap p-value for the AR test of beta = 0 (restricted residuals,
    Webb six-point weights). Under H0, y depends on the controls W only, so draws are
    y* = W g_hat + u_hat * w_g. The statistic is the cluster-robust Wald test of the Zs
    coefficients in the regression of y on (Zs, W)."""
    Q = np.column_stack([Zs, W]); n, k = Q.shape; L = Zs.shape[1]
    _, g = np.unique(cluster, return_inverse=True); G = g.max() + 1
    if L >= G:
        return np.nan                       # cluster-robust Wald is singular
    A = np.linalg.inv(Q.T @ Q); Az = A[:L, :]
    adj = vcov_scale(n, k, 0, cluster)
    def stat_many(Y):                       # Y: n x B
        Bc = A @ (Q.T @ Y); E = Y - Q @ Bc
        S = np.zeros((G, k, Y.shape[1]))
        np.add.at(S, g, Q[:, :, None] * E[:, None, :])
        T = np.einsum("gkb,lk->glb", S, Az)            # G x L x B
        V = np.einsum("glb,gmb->blm", T, T) * adj      # B x L x L
        bz = Bc[:L, :].T                               # B x L
        return np.einsum("bl,bl->b", bz, np.linalg.solve(V, bz[:, :, None])[:, :, 0])
    t0 = stat_many(y[:, None])[0]
    fr = W @ np.linalg.lstsq(W, y, rcond=None)[0]; u = y - fr
    rng = np.random.default_rng(seed)
    webb = np.array([-np.sqrt(1.5), -1, -np.sqrt(0.5), np.sqrt(0.5), 1, np.sqrt(1.5)])
    w = webb[rng.integers(0, 6, size=(G, B))]
    tb = stat_many(fr[:, None] + u[:, None] * w[g, :])
    return (1 + np.sum(tb >= t0)) / (B + 1)


# --------------------------------------------------------------------------------------
# Plug-in Lasso (hdm::rlasso defaults)
# --------------------------------------------------------------------------------------
def _weighted_lasso(X, y, lam0, psi):
    """argmin (1/n)||y - Xb||^2 + (lam0/n) sum_j psi_j |b_j|  (X, y centered)."""
    n = len(y)
    m = Lasso(alpha=lam0 / (2 * n), fit_intercept=False, tol=1e-10, max_iter=100000)
    m.fit(X / psi, y)
    return m.coef_ / psi


def rlasso(X, y, c=1.1, gamma=None, lambda_mult=1.0, num_iter=15, tol=1e-5):
    """Plug-in Lasso with heteroskedasticity-robust penalty loadings (Belloni, Chen,
    Chernozhukov and Hansen 2012), following hdm::rlasso(post = TRUE):
      lambda0 = lambda_mult * 2 c sqrt(n) Phi^{-1}(1 - gamma/(2p)),
      psi_j   = sqrt((1/n) sum_i x_ij^2 e_i^2),
    with e initially the residuals from OLS of y on the 5 regressors most correlated
    with y, then the post-Lasso residuals, iterating until the residual s.d. settles.
    As in hdm, the first pass uses half the penalty. Returns a boolean selection mask."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    n, p = X.shape
    sel = np.zeros(p, bool)
    X = X - X.mean(axis=0); y = y - y.mean()
    live = np.sqrt((X ** 2).mean(axis=0)) > 1e-12      # constant columns never enter
    if not live.any():
        return sel
    Xl = X[:, live]; pl = Xl.shape[1]
    gamma = 0.1 / np.log(n) if gamma is None else gamma
    lam0 = lambda_mult * 2 * c * np.sqrt(n) * stats.norm.ppf(1 - gamma / (2 * pl))

    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.abs([np.corrcoef(Xl[:, j], y)[0, 1] for j in range(pl)])
    top = np.argsort(-np.nan_to_num(corr))[:min(5, pl)]
    e = y - Xl[:, top] @ np.linalg.lstsq(Xl[:, top], y, rcond=None)[0]
    psi = np.maximum(np.sqrt(((Xl ** 2) * (e ** 2)[:, None]).mean(axis=0)), 1e-12)

    s0 = np.std(y, ddof=1)
    for it in range(num_iter):
        b = _weighted_lasso(Xl, y, lam0 / 2 if it == 0 else lam0, psi)
        s = b != 0
        e = y - Xl[:, s] @ np.linalg.lstsq(Xl[:, s], y, rcond=None)[0] if s.any() else y
        psi = np.maximum(np.sqrt(((Xl ** 2) * (e ** 2)[:, None]).mean(axis=0)), 1e-12)
        s1 = np.std(e, ddof=1)
        if abs(s0 - s1) < tol:
            break
        s0 = s1
    sel[np.flatnonzero(live)[s]] = True
    return sel


# --------------------------------------------------------------------------------------
# Triple selection
# --------------------------------------------------------------------------------------
def select_controls(y, d, Z, X, F=None, select_instruments=True, z_step="dhat",
                    d_on_x=False, lambda_mult=1.0):
    """Steps 0-3. y, d: vectors; Z: n x L candidate instruments; X: n x p candidate
    controls; F: n x f forced-in controls (or None). y may be None to run only the
    outcome-independent steps (1 and 3).
      z_step = "dhat": Lasso of dhat on X (memo / CHS 2015)
               "each": Lasso of each selected instrument on X, union
               "none": skip (valid only if Z is as good as randomly assigned)
      d_on_x : also run a Lasso of d on X (more conservative; not in the memo)
    Returns dict of boolean masks z, step1, step2, step3, step_dx, plus dhat."""
    n = len(d)
    B = np.ones((n, 1)) if F is None else np.column_stack([np.ones(n), F])
    d0, Z0, X0 = residualize(d, B), residualize(Z, B), residualize(X, B)
    out = dict(no_instrument_selected=False)
    if select_instruments:
        s = rlasso(np.column_stack([Z0, X0]), d0, lambda_mult=lambda_mult)
        z_sel, x1 = s[:Z.shape[1]], s[Z.shape[1]:]
        if not z_sel.any():
            out["no_instrument_selected"] = True
            z_sel = np.ones(Z.shape[1], bool)
    else:
        z_sel = np.ones(Z.shape[1], bool)
        Bz = np.column_stack([np.ones(n), Z0])
        x1 = rlasso(residualize(X0, Bz), residualize(d0, Bz), lambda_mult=lambda_mult)
    R1 = np.column_stack([Z0[:, z_sel], X0[:, x1]])
    dhat = R1 @ np.linalg.lstsq(R1, d0, rcond=None)[0]   # post-Lasso first stage
    if z_step == "dhat":
        x3 = rlasso(X0, dhat, lambda_mult=lambda_mult)
    elif z_step == "each":
        x3 = np.zeros(X.shape[1], bool)
        for j in np.flatnonzero(z_sel):
            x3 |= rlasso(X0, Z0[:, j], lambda_mult=lambda_mult)
    else:
        x3 = np.zeros(X.shape[1], bool)
    out.update(z=z_sel, step1=x1, step3=x3, dhat=dhat,
               step_dx=rlasso(X0, d0, lambda_mult=lambda_mult) if d_on_x
               else np.zeros(X.shape[1], bool))
    if y is not None:
        out["step2"] = rlasso(X0, residualize(y, B), lambda_mult=lambda_mult)
    return out


def orthogonal_iv(y, d, X, F, sel):
    """CHS (2015) partialling-out version, as in hdm::rlassoIV(select.X, select.Z):
    rho_y = y - E[y|x] (post-Lasso on X_2), v = dhat - E[dhat|x] (post-Lasso on X_3),
    rho_d = d - E[dhat|x]; beta = (v'rho_y)/(v'rho_d), HC0 SE."""
    n = len(d)
    B = np.ones((n, 1)) if F is None else np.column_stack([np.ones(n), F])
    y0, d0, X0 = residualize(y, B), residualize(d, B), residualize(X, B)
    def fit(v, s):
        return X0[:, s] @ np.linalg.lstsq(X0[:, s], v, rcond=None)[0] if s.any() else 0 * v
    ry = y0 - fit(y0, sel["step2"])
    m = fit(sel["dhat"], sel["step3"])
    v, rd = sel["dhat"] - m, d0 - m
    b = (v @ ry) / (v @ rd)
    eps = ry - b * rd
    return b, np.sqrt(np.sum(v ** 2 * eps ** 2)) / abs(v @ rd)


def post_selection_iv(y, d, Zs, C, cluster):
    """Final unpenalized 2SLS and its diagnostics. C includes the intercept."""
    X = np.column_stack([d, C]); Zf = np.column_stack([Zs, C])
    if Zf.shape[1] >= len(y) - 1:
        raise ValueError(f"{Zf.shape[1]} instruments + controls for {len(y)} observations")
    b, V, e = tsls(y, X, Zf, hc=0)
    se = np.sqrt(V[0, 0])
    _, Vc, _ = tsls(y, X, Zf, cluster=cluster)
    F, pr2 = first_stage_stats(d, Zs, C)
    def safe(f, fallback):                  # near-singular weight matrices -> NaN, not a crash
        try:
            return f()
        except np.linalg.LinAlgError:
            return fallback
    J = (safe(lambda: hansen_j(y, d, Zs, C, e), (np.nan, Zs.shape[1] - 1, np.nan))
         if Zs.shape[1] > 1 else (np.nan, 0, np.nan))
    ar_p, ar_lo, ar_hi, ar_shape = safe(lambda: anderson_rubin(y, d, Zs, C, b[0], se),
                                        (np.nan, np.nan, np.nan, "failed"))
    return dict(coef=b[0], se=se, p=2 * stats.norm.sf(abs(b[0] / se)),
                se_cl=np.sqrt(Vc[0, 0]), F=F, partial_R2=pr2,
                J=J[0], J_df=J[1], J_p=J[2],
                ar_p=ar_p, ar_lo=ar_lo, ar_hi=ar_hi, ar_shape=ar_shape,
                wcb_ar_p=safe(lambda: wild_cluster_ar_p(y, Zs, C, cluster), np.nan))


def drop_collinear_instruments(Zs, names, C, out):
    """Memo section 2: if the selected shares are (nearly) collinear with each other or
    the intercept, drop the smallest selected share (by mean) until they are not."""
    keep = list(range(Zs.shape[1]))
    while keep and len(independent_cols(Zs[:, keep], C, tol=1e-6)) < len(keep):
        j = min(keep, key=lambda k: Zs[:, k].mean())
        out(f"  note: selected shares nearly collinear; dropping the smallest, {names[j]}")
        keep.remove(j)
    return keep


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load(data_dir, groups_path):
    pq, dta = (os.path.join(data_dir, f"cross_section.{x}") for x in ("parquet", "dta"))
    if os.path.exists(pq):
        cs = pd.read_parquet(pq)
    elif os.path.exists(dta):
        cs = pd.read_stata(dta, convert_categoricals=False)
    else:
        sys.exit(f"{pq} not found. Build it first: "
                 "python -I dataset_construction/build_datasets.py")
    with open(groups_path) as f:
        G = json.load(f)["cross_section"]
    return cs, G


def clean_pool(cs, pool, out):
    """Memo section 3: drop pool variables missing for > 15% of municipalities; impute
    the sample mean for the rest (their missing-indicator columns stay in the pool)."""
    frac = cs[pool].isna().mean()
    dropped = frac[frac > MAX_MISSING].index.tolist()
    imputed = frac[(frac > 0) & (frac <= MAX_MISSING)].index.tolist()
    kept = [c for c in pool if c not in dropped]
    X = cs[kept].astype(float).copy()
    if imputed:
        X[imputed] = X[imputed].fillna(X[imputed].mean())
    out(f"Control pool: {len(pool)} candidates; dropped {len(dropped)} missing for > "
        f"{MAX_MISSING:.0%}; mean-imputed {len(imputed)}; {len(kept)} used.")
    if dropped:
        out(f"  dropped: {', '.join(dropped)}")
    if imputed:
        out(f"  imputed: {', '.join(imputed)}")
    return X


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def run(args):
    lines = []
    def out(s=""):
        print(s)
        lines.append(s)

    cs, G = load(args.data_dir, args.groups)
    n = len(cs)
    cluster = cs[CLUSTER].to_numpy()
    outcomes = sum(TABLES.values(), [])
    specs = [s for s in SPECS if not args.quick or s["key"] in QUICK]

    out(f"Triple-selection post-Lasso IV: Ajzenman, Dominguez & Undurraga (2023), "
        f"Tables VI-IX (cross-section, N = {n}, {len(np.unique(cluster))} regions)")
    out(f"Plug-in Lasso: c = 1.1, gamma = 0.1/log(n) = {0.1 / np.log(n):.4f}, "
        f"heteroskedastic loadings; instrument step: {args.z_step}"
        f"{'; plus Lasso of d on X' if args.d_on_x else ''}")
    Xpool = clean_pool(cs, G["controls"]["pretreatment_pool"], out)

    rows, sel_rows, est = [], [], {}
    for sp in specs:
        endog = sp.get("endog", ENDOG); lam = sp.get("lambda_mult", 1.0)
        forced = sp["forced"]; select_x = sp.get("select_x", True)
        zcols = [BARTIK] if sp["inst"] == "bartik" else list(G["instruments"][sp["inst"]])
        xcols = [c for c in Xpool.columns if c not in sp.get("drop", [])]
        need = [endog] + zcols + forced + outcomes
        if cs[need].isna().any().any():
            bad = cs[need].columns[cs[need].isna().any()].tolist()
            sys.exit(f"{sp['key']}: missing values in {bad}; check the build.")
        d = cs[endog].to_numpy(float)
        Z = cs[zcols].to_numpy(float)
        X = Xpool[xcols].to_numpy(float)
        F = cs[forced].to_numpy(float) if forced else None
        live = np.flatnonzero(Z.std(axis=0) > 1e-12)
        if len(live) < Z.shape[1]:
            out(f"  note: dropping constant instruments "
                f"{[zcols[j] for j in range(len(zcols)) if j not in live]}")
            Z, zcols = Z[:, live], [zcols[j] for j in live]

        out(f"\n=== Specification {sp['key']}: {sp['label']} ===")
        out(f"  endogenous {endog}; {len(zcols)} candidate instrument(s); "
            f"{len(xcols) if select_x else 0} candidate controls; always included: "
            f"{', '.join(['intercept'] + forced)}; lambda = {lam} x plug-in")
        multi = sp["inst"] != "bartik"
        none_x = np.zeros(len(xcols), bool)
        if select_x:
            base = select_controls(None, d, Z, X, F, select_instruments=multi,
                                   z_step=args.z_step, d_on_x=args.d_on_x, lambda_mult=lam)
        else:
            base = dict(z=np.ones(len(zcols), bool), step1=none_x, step3=none_x,
                        step_dx=none_x, no_instrument_selected=False)
        Cbase = np.column_stack([np.ones(n)] + ([F] if F is not None else []))
        zs = np.flatnonzero(base["z"])
        zs = zs[drop_collinear_instruments(Z[:, zs], [zcols[j] for j in zs], Cbase, out)]
        if base["no_instrument_selected"]:
            out("  Step 1 selected no instrument: the first stage is too weak at this "
                "penalty, so no post-Lasso IV estimate is reported.")
            nan = dict(coef=np.nan, se=np.nan, p=np.nan, se_cl=np.nan, F=np.nan,
                       partial_R2=np.nan, J=np.nan, J_df=0, J_p=np.nan, ar_p=np.nan,
                       ar_lo=np.nan, ar_hi=np.nan, ar_shape="-", wcb_ar_p=np.nan)
            for y_name in outcomes:
                r = dict(nan, spec=sp["key"], label=sp["label"], endog=endog,
                         lambda_mult=lam, outcome=y_name, n=n, n_inst=0, n_controls=0,
                         n_step1=0, n_step2=0, n_step3=0, no_instrument_selected=True,
                         y08_selected=False)
                rows.append(r); est[(sp["key"], y_name)] = r
            continue
        out(f"  instruments used ({len(zs)}): {', '.join(zcols[j] for j in zs)}")
        step3_name = {"dhat": "step 3 (dhat on X)", "each": "step 3 (each instrument on X)",
                      "none": "step 3 (skipped)"}[args.z_step]
        steps = [("step 1 (d on Z, X)", "step1"), (step3_name, "step3")]
        if args.d_on_x:
            steps.append(("d on X", "step_dx"))
        for nm, key in steps:
            s = [xcols[j] for j in np.flatnonzero(base[key])]
            out(f"  {nm}: {len(s)} selected{': ' + ', '.join(s) if s else ''}")
        for j in zs:
            sel_rows.append(dict(spec=sp["key"], outcome="(all)", step="instrument",
                                 variable=zcols[j]))
        for key in ("step1", "step3", "step_dx"):
            for j in np.flatnonzero(base[key]):
                sel_rows.append(dict(spec=sp["key"], outcome="(all)", step=key,
                                     variable=xcols[j]))

        Xr = residualize(X, Cbase)
        for y_name in outcomes:
            y = cs[y_name].to_numpy(float)          # already x100 in the built data
            s2 = (rlasso(Xr, residualize(y, Cbase), lambda_mult=lam) if select_x
                  else none_x)
            S = base["step1"] | s2 | base["step3"] | base["step_dx"]
            Xs = X[:, S]
            Xs = Xs[:, independent_cols(Xs, Cbase)] if S.any() else Xs
            C = np.column_stack([Cbase, Xs])
            r = post_selection_iv(y, d, Z[:, zs], C, cluster)
            y08 = f"x_y08_{y_name[2:]}"
            r.update(spec=sp["key"], label=sp["label"], endog=endog, lambda_mult=lam,
                     outcome=y_name, n=n, n_inst=len(zs), n_controls=C.shape[1] - 1,
                     n_step1=int(base["step1"].sum()), n_step2=int(s2.sum()),
                     n_step3=int(base["step3"].sum()),
                     no_instrument_selected=base["no_instrument_selected"],
                     y08_selected=bool(y08 in xcols and S[xcols.index(y08)]))
            if select_x:
                r["coef_orth"], r["se_orth"] = orthogonal_iv(y, d, X, F, dict(base, step2=s2))
            if r["y08_selected"]:                   # memo: report with and without it
                S2 = S.copy(); S2[xcols.index(y08)] = False
                C2 = np.column_stack([Cbase, X[:, S2]])
                b2, V2, _ = tsls(y, np.column_stack([d, C2]),
                                 np.column_stack([Z[:, zs], C2]), hc=0)
                r["coef_wo_y08"], r["se_wo_y08"] = b2[0], np.sqrt(V2[0, 0])
            rows.append(r)
            est[(sp["key"], y_name)] = r
            for j in np.flatnonzero(s2):
                sel_rows.append(dict(spec=sp["key"], outcome=y_name, step="step2",
                                     variable=xcols[j]))

        r0 = est[(sp["key"], outcomes[0])]
        out(f"  first stage (with outcome-specific controls; shown for {outcomes[0][2:]}): "
            f"robust F = {r0['F']:.2f}, partial R2 = {r0['partial_R2']:.3f}")
        n2 = [est[(sp["key"], y)]["n_step2"] for y in outcomes]
        out(f"  step 2 (y on X): {min(n2)}-{max(n2)} controls selected per outcome "
            f"(median {int(np.median(n2))})")
        if max([int(base["step1"].sum()), int(base["step3"].sum())] + n2) > 10:
            out("  NOTE: a step selected more than 10 variables; treat as fragile (memo).")

    # ---- Paper check
    if ("paper", "d_del_problema3") in est:
        r = est[("paper", "d_del_problema3")]
        out(f"\nCheck: paper specification, del_problema3 = {r['coef']:.2f} ({r['se']:.2f}), "
            f"F = {r['F']:.2f}; paper 18.61 (6.79), F = 17.35")

    # ---- Tables: coefficient (HC0 SE) [p]
    keys = [sp["key"] for sp in specs]
    for t, ys in TABLES.items():
        out(f"\n=== Table {t}: coefficient (HC0 SE) [p] ===")
        out(f"{'':20s}" + "".join(f"{k:>24s}" for k in keys))
        for y in ys:
            out(f"{y[2:]:20s}" + "".join(
                f"{est[(k, y)]['coef']:7.2f} ({est[(k, y)]['se']:5.2f}) "
                f"[{est[(k, y)]['p']:.3f}]".rjust(24) for k in keys))

    # ---- Weak-IV / few-cluster robust inference and checks, one block per specification
    def f3(v):
        return "    -" if v is None or np.isnan(v) else f"{v:5.3f}"
    def f2(v):
        return "     -" if v is None or np.isnan(v) else f"{v:6.2f}"
    for k in keys:
        out(f"\n=== Inference and checks: {k} ===")
        out(f"{'':20s}{'coef':>7s}{'HC0 SE':>8s}{'AR p':>7s}{'WCB-AR p':>9s}{'cl. SE':>8s}"
            f"{'J p':>7s}{'#ctl':>5s}{'orth.':>8s}  AR 95% set")
        for y in outcomes:
            r = est[(k, y)]
            s = (f"{y[2:]:20s}{r['coef']:7.2f}{r['se']:8.2f}  {f3(r['ar_p'])}    "
                 f"{f3(r['wcb_ar_p'])}{r['se_cl']:8.2f}  {f3(r['J_p'])}{r['n_controls']:5d}"
                 f"  {f2(r.get('coef_orth'))}  [{r['ar_lo']:.2f}, {r['ar_hi']:.2f}] "
                 f"{r['ar_shape']}")
            if r["y08_selected"]:
                s += f"; without x_y08_{y[2:]}: {r['coef_wo_y08']:.2f} ({r['se_wo_y08']:.2f})"
            out(s)

    out("\nNotes: outcomes x100; coefficients are the effect of a one-unit change in the "
        "log immigrant ratio, in percentage points.\nIV SEs HC0 with normal p-values "
        "(Stata ivreg2, robust); first-stage F HC1. Post-selection SEs treat the selected "
        "sets as fixed.\nAR p: Anderson-Rubin test of beta = 0 on the instruments used "
        "(HC0). WCB-AR p: same test, cluster-robust by region, wild cluster bootstrap "
        f"with Webb weights ({B_WILD} draws).\ncl. SE: region-clustered, "
        "G/(G-1)(n-1)/(n-k), with only 15 clusters; prefer WCB-AR p. J p: Hansen J "
        "(over-identified specifications only).\northogonal: CHS (2015) partialling-out "
        "estimator (hdm::rlassoIV analogue); it should be close to the post-Lasso 2SLS.")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "triple_selection_output.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    res = pd.DataFrame(rows)
    res["table"] = res["outcome"].map({y: t for t, ys in TABLES.items() for y in ys})
    first = ["spec", "label", "endog", "lambda_mult", "table", "outcome", "n", "coef", "se",
             "p", "se_cl", "ar_p", "wcb_ar_p", "ar_lo", "ar_hi", "ar_shape", "F",
             "partial_R2", "J", "J_df", "J_p", "n_inst", "n_controls"]
    res = res[first + [c for c in res.columns if c not in first]].drop(columns="label")
    res.to_csv(os.path.join(args.out_dir, "triple_selection_results.csv"), index=False,
               float_format="%.6g")
    sel = (pd.DataFrame(sel_rows, columns=["spec", "outcome", "step", "variable"])
           .groupby(["spec", "outcome", "step"], sort=False)["variable"]
           .agg(lambda v: ";".join(v)).reset_index(name="variables"))
    sel.to_csv(os.path.join(args.out_dir, "triple_selection_selected.csv"), index=False)


# --------------------------------------------------------------------------------------
# Self-test on simulated data (no replication data needed)
# --------------------------------------------------------------------------------------
def simulate(rng, n=101, p=60, L=11, beta=0.0, conf=0.4, bw1=1.3):
    """101 'municipalities', 11 multinomial-logit 2008 shares and 60 Toeplitz-correlated
    controls. True beta = 0. x1 raises the share of nationality 1 AND the outcome change
    (a 'place' confounder), x2 is a pull factor (d only), x3 predicts y only."""
    Sig = 0.5 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    X = rng.standard_normal((n, p)) @ np.linalg.cholesky(Sig).T
    a = np.array([1.0, 0.3, 0.2, 0, 0, 0, 0, 0, 0, -1.5, -1.5, 0.5])
    bw = np.zeros(L + 1); bw[0] = bw1
    U = a + np.outer(X[:, 0], bw) + 0.8 * rng.standard_normal((n, L + 1))
    th = np.exp(U); th /= th.sum(axis=1, keepdims=True); th = th[:, :L]
    g = np.array([0.6, 0.5, 0.3, 0.3, 0.4, 0.3, 0.2, 0.3, 0.2, 2.0, 1.8])
    v = rng.standard_normal(n)
    d = 8 * (th @ g) + 0.5 * X[:, 1] + v
    y = beta * d + conf * X[:, 0] + 0.5 * X[:, 2] + 0.5 * v + rng.standard_normal(n)
    return y, d, (th @ g)[:, None], th, X


def selftest(reps):
    rng = np.random.default_rng(SEED)
    y, d, zb, th, X = simulate(rng)
    n = len(y); W = np.ones((n, 1))
    C = np.column_stack([W, X[:, :3]])
    b, V, _ = tsls(y, np.column_stack([d, C]), np.column_stack([zb, C]))
    Q = np.column_stack([zb, C])
    rf, fs = (np.linalg.lstsq(Q, v, rcond=None)[0][0] for v in (y, d))
    print(f"2SLS {b[0]:.6f} vs reduced form / first stage {rf / fs:.6f}")
    Xc, yc = X - X.mean(0), y - y.mean(); psi = np.sqrt((Xc ** 2).mean(0)); lam0 = 30.0
    bl = _weighted_lasso(Xc, yc, lam0, psi)
    grad = 2 * Xc.T @ (yc - Xc @ bl)                    # KKT: = lam0 psi_j sign(b_j)
    act = bl != 0
    print(f"Weighted-Lasso KKT: active max |grad - lam psi sign(b)| = "
          f"{np.max(np.abs(grad[act] - lam0 * psi[act] * np.sign(bl[act]))):.2e}; "
          f"inactive max |grad| / (lam psi) = "
          f"{np.max(np.abs(grad[~act]) / (lam0 * psi[~act])):.3f} (must be <= 1)")
    sel = select_controls(y, d, zb, X, select_instruments=False)
    S = sel["step1"] | sel["step2"] | sel["step3"]
    print("Selected controls (truth: x1 confounder, x2 pull factor, x3 outcome only):",
          [f"x{j + 1}" for j in np.flatnonzero(S)])
    if not reps:
        return
    keys = ["no controls", "oracle", "TS, no dhat step", "TS (memo)", "TS, 11 shares"]
    res = {k: [] for k in keys}
    cl = np.arange(n) % 15
    for _ in range(reps):
        y, d, zb, th, X = simulate(rng)
        res["no controls"].append(post_selection_iv(y, d, zb, W, cl))
        res["oracle"].append(post_selection_iv(y, d, zb, np.column_stack([W, X[:, :3]]), cl))
        for k, zz, multi, zst in (("TS, no dhat step", zb, False, "none"),
                                  ("TS (memo)", zb, False, "dhat"),
                                  ("TS, 11 shares", th, True, "dhat")):
            s = select_controls(y, d, zz, X, select_instruments=multi, z_step=zst)
            S = s["step1"] | s["step2"] | s["step3"]
            res[k].append(post_selection_iv(y, d, zz[:, s["z"]],
                                            np.column_stack([W, X[:, S]]), cl))
    print(f"\nMonte Carlo, {reps} draws, true beta = 0 (size = rejection rate of a 5% test)")
    for k in keys:
        c = np.array([r["coef"] for r in res[k]]); s = np.array([r["se"] for r in res[k]])
        ar = np.array([r["ar_p"] for r in res[k]])
        print(f"  {k:18s} mean {c.mean():6.3f}  sd {c.std():.3f}  mean SE {s.mean():.3f}  "
              f"size t {np.mean(np.abs(c / s) > 1.96):.3f}  size AR {np.mean(ar < 0.05):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data_dir", nargs="?", default="data")
    ap.add_argument("out_dir", nargs="?", default="rep_results")
    ap.add_argument("--groups", default="docs/variable_groups.json")
    ap.add_argument("--z-step", choices=["dhat", "each", "none"], default="dhat",
                    help="instrument step: dhat on X (memo), each instrument on X, or none")
    ap.add_argument("--d-on-x", action="store_true",
                    help="also select controls with a Lasso of d on X (not in the memo)")
    ap.add_argument("--quick", action="store_true", help="paper, bartik_ts and primary only")
    ap.add_argument("--selftest", action="store_true", help="checks on simulated data")
    ap.add_argument("--selftest-reps", type=int, default=200)
    args = ap.parse_args()
    if args.selftest:
        selftest(args.selftest_reps)
    else:
        run(args)


if __name__ == "__main__":
    main()
