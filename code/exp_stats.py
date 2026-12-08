"""
exp_stats.py -- statistical models of the experiments (main Figs. 5, 6; Supplementary Figs. 3-15).

Data:        data/experimental/*.csv   (raw counts, exported unchanged from the lab spreadsheets)
Posteriors:  data/posteriors/*.nc      (the MCMC fits shown in the paper; refit with refit=True)

Models (PyMC 5.22, NUTS, 4 chains x 12,000 draws after 2,000 tuning steps, random_seed=42):

  Fig. 5    lifetime reproductive success (LRS) of single mothers per generation:
              LRS_i ~ NegBinomial(mu_i, alpha),  log mu_i = b0 + sum_g beta_g [generation_i = g]
              b0 ~ N(5, 2), beta_g ~ N(0, 2), alpha ~ Exp(1); rate ratio RR_g = exp(beta_g) vs P0;
              period means: mean of exp(b0 + beta_g) over the induction (F) / reversal (R) generations.
  Fig. 6    brood size of Eu and St mothers, two replicate experiments (rep 0 = replicate 1, rep 1 =
            replicate 2), per day (daily model) or summed over days (lifetime model):
              y_i ~ NegBinomial(mu_i, alpha_day),  log mu_i = b0[rep, day] + beta[day] * is_Eu_i
              b0 ~ N(5, 2), beta ~ N(0, 2), alpha ~ Exp(1); RR = exp(beta) (Eu / St), shared by the replicates.

Bayes factors BF01 (H0: RR = 1):
  * Savage-Dickey density ratio on the effect parameter (prior log RR ~ N(0, 2)); sensitivity with a
    narrower alternative prior log RR ~ N(0, 0.5) by importance reweighting.
  * Derived quantity (reversal / induction RR of Fig. 5): generalized
    Savage-Dickey, with the prior density at the null obtained by simulating the model's priors.

Power analysis (Supplementary Figs. 14, 15): simulation-based Bayesian power analysis (BARG; Kruschke &
Liddell 2018). 
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
import arviz as az
from scipy.special import gammaln, xlogy
from scipy.stats import norm, gaussian_kde

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "experimental"
POSTERIORS = ROOT / "data" / "posteriors"
POWER_DIR = ROOT / "data" / "model" / "power"
REFERENCE = ROOT / "data" / "reference"


def _import_pymc():
    """PyMC is only needed to (re)fit or rebuild a model; plotting from the stored posteriors works without
    a C compiler. PyTensor 2.30 passes '-ld64' on macOS >= 15, which recent Xcode linkers reject."""
    try:
        from pytensor.link.c.cmodule import GCC_compiler as _GCC
        _orig = _GCC.compile_args
        _GCC.compile_args = staticmethod(lambda *a, **k: [f for f in _orig(*a, **k) if f != "-ld64"])
    except Exception:
        pass
    import pymc as pm
    return pm

# ============================================================================ settings
SAMPLE_KW = dict(draws=12000, tune=2000, chains=4, target_accept=0.9, return_inferencedata=True,
                 random_seed=42, progressbar=False)
REPS = ["Replicate 1", "Replicate 2"]

# power analysis / Bayes factors (as in the paper)
ROPE = (0.9, 1 / 0.9)          # region of practical equivalence on the rate ratio (+-10 %)
PRECISION_WIDTH = 0.5
TARGET_RR = 1.25
PRIOR_ALPHA_RATE = 1.0         # alpha ~ Exponential(1), as in the models
VAGUE_ALPHA_RATE = 0.01
N_POST = 600                   # posterior draws per simulated experiment (for its HDI)
RR_GRID = np.exp(np.linspace(np.log(0.5), np.log(2.0), 41))
N_GRID = np.arange(2, 63, 3)
ALPHA_GRID = np.logspace(-2, 3, 70)
PRIOR_SD_EFFECT = 2.0          # effect ~ Normal(0, 2) on the log scale, as in the models
ALT_SD_EFFECT = 0.5            # BF sensitivity: alternative prior log RR ~ Normal(0, 0.5)
BF_DECISION = 0.95             # posterior P(H0) needed to accept (1 - 0.95: to reject) H0 (BARG Fig. 2)
N_PRIOR = 400_000              # prior draws for the generalized Savage-Dickey ratio
RNG = np.random.default_rng(2026)   # random stream of the power simulations


def reset_rng(seed=2026):
    """Restart the random stream of the power simulations (the paper's values use seed 2026, starting with
    Fig. 5 and then Fig. 6; see simulate_power)."""
    global RNG
    RNG = np.random.default_rng(seed)


COL_ST, COL_EU = sns.color_palette("rocket_r", n_colors=2)      # non-predatory (St), predatory (Eu)
EXPOSURE = "#F5DEB3"           # generations on Novosphingobium
HDI_GRAY = "#C8C8C8"
RR_BLUE = "#85D5E9"
BF_BLUE = "#1F9BD7"
PR_COLOR = "#B35900"


# ============================================================================ data
def load_fig5(line):
    """LRS per mother; line = 'F5Rev' (five generations on Novosphingobium) or 'F10Rev' (ten)."""
    data = pd.read_csv(DATA / f"fig5_LRS_{line}.csv")
    data["Diet"] = data["Diet"].astype(str).str.strip()
    return data


def load_replicate1(sheet):
    df = pd.read_csv(DATA / f"fig6_brood_replicate1_{sheet}.csv")
    df["MF"] = df["MF"].astype(str).str.strip()
    return df, ["D1", "D2", "D3", "D4"]


def load_replicate2(sheet):
    """Only the day columns are used. In F5R3 the 'D3' count covers days 3 and 4 together."""
    df = pd.read_csv(DATA / f"fig6_brood_replicate2_{sheet}.csv").rename(columns={"Mouth-form": "MF"})
    df = df[df["MF"].notna()].copy()
    df["MF"] = df["MF"].astype(str).str.strip()
    days = [c for c in df.columns if str(c).startswith("D") and df[c].notna().any()]
    if sheet == "F5R3":
        df = df.rename(columns={"D3": "D3+D4"})
        days = ["D3+D4" if d == "D3" else d for d in days]
    return df[["MF"] + days].reset_index(drop=True), days


def load_fig6():
    """{sheet: (wide df with columns MF, rep (0/1) and day columns, day list)} for F5R1, F5R2, F5R3."""
    out = {}
    for sheet in ["F5R1", "F5R2", "F5R3"]:
        d_new, days = load_replicate2(sheet)
        d_old = load_replicate1(sheet)[0].copy()
        if "D3+D4" in days:
            d_old["D3+D4"] = d_old["D3"] + d_old["D4"]
        out[sheet] = (pd.concat([d_old[["MF"] + days].assign(rep=0), d_new[["MF"] + days].assign(rep=1)],
                                ignore_index=True), days)
    return out


def add_total(df, days):
    """Lifetime brood (sum over days); mothers with a missing day are dropped."""
    t = df.copy()
    t["LRS"] = t[days].sum(axis=1, min_count=len(days))
    return t.dropna(subset=["LRS"])[["MF", "rep", "LRS"]]


def fmt_gen(g):
    """'F1N' -> 'F1', 'F5R2' -> 'R2' (generation labels of Fig. 5)."""
    return g[:-1] if g.endswith("N") else (g[g.find("R"):] if "R" in g else g)


def day_label(d):
    if d.startswith("D"):
        return "Day " + "+".join(p.lstrip("D") for p in d.split("+"))
    return d


# ============================================================================ models
def fig5_design(data):
    treatments = list(data["Diet"].unique())
    names = treatments[1:]
    ind_idx = [i for i, n in enumerate(names) if n.endswith("N")]
    rev_idx = [i for i, n in enumerate(names) if "R" in n]
    return treatments, ind_idx, rev_idx


def fit_fig5(data, sample_kw=None, build_only=False):
    """NB regression of LRS on generation (reference P0), with induction and reversal period means."""
    pm = _import_pymc()
    treatments, ind_idx, rev_idx = fig5_design(data)
    X_df = pd.get_dummies(pd.Categorical(data["Diet"], categories=treatments), drop_first=True, dtype=int)
    names = list(X_df.columns)
    with pm.Model(coords={"effect": names}) as model:
        intercept = pm.Normal("intercept", 5, 2)
        effects = pm.Normal("effects", 0, 2, dims="effect")
        alpha = pm.Exponential("alpha", 1.0)
        pm.NegativeBinomial("counts", mu=pm.math.exp(intercept + pm.math.dot(X_df.values, effects)),
                            alpha=alpha, observed=data["Total"].values)
        pm.Deterministic("rate_ratio", pm.math.exp(effects), dims="effect")
        gen_mean = pm.Deterministic("gen_mean", pm.math.exp(intercept + effects), dims="effect")
        ind = pm.Deterministic("induction_period_mean", pm.math.mean(gen_mean[ind_idx]))
        rev = pm.Deterministic("reversal_period_mean", pm.math.mean(gen_mean[rev_idx]))
        pm.Deterministic("reversal_vs_induction_rr", rev / ind)
        if build_only:
            return model
        return pm.sample(**{**SAMPLE_KW, **(sample_kw or {})})


def fit_fig6(data, days, sample_kw=None, build_only=False):
    """NB model with a replicate-specific baseline and an Eu effect shared by the two replicates."""
    pm = _import_pymc()
    long = data.melt(id_vars=["MF", "rep"], value_vars=days, var_name="day", value_name="y").dropna()
    di = long["day"].map({d: i for i, d in enumerate(days)}).values
    ri = long["rep"].values.astype(int)
    eu = (long["MF"] == "Eu").astype(int).values
    with pm.Model(coords={"day": days, "rep": REPS}) as model:
        intercept = pm.Normal("intercept", 5, 2, dims=("rep", "day"))
        alpha = pm.Exponential("alpha", 1.0, dims="day")
        eff = pm.Normal("effect_eu", 0, 2, dims="day")
        log_mu = intercept[ri, di] + eu * eff[di]
        pm.Deterministic("rate_ratio", pm.math.exp(eff), dims="day")
        pm.NegativeBinomial("counts", mu=pm.math.exp(log_mu), alpha=alpha[di], observed=long["y"].values.astype(int))
        if build_only:
            return model
        return pm.sample(**{**SAMPLE_KW, **(sample_kw or {})})


def load_or_fit(name, fit, refit=False):
    """Posterior data/posteriors/<name>.nc; refit=True runs the MCMC again (and overwrites the file)."""
    path = POSTERIORS / f"{name}.nc"
    if path.exists() and not refit:
        return az.from_netcdf(path)
    trace = fit()
    trace.to_netcdf(path)
    return trace


def fig5_posteriors(refit=False):
    out = {}
    for line in ["F5Rev", "F10Rev"]:
        data = load_fig5(line)
        out[line] = (data, load_or_fit(f"fig5_{line}", lambda d=data: fit_fig5(d), refit))
    return out


def fig6_posteriors(refit=False):
    out = {}
    for sheet, (data, days) in load_fig6().items():
        tot = add_total(data, days)
        out[sheet] = dict(
            data=data, days=days, total=tot,
            daily=load_or_fit(f"fig6_{sheet}_daily", lambda d=data, dd=days: fit_fig6(d, dd), refit),
            lifetime=load_or_fit(f"fig6_{sheet}_lifetime", lambda t=tot: fit_fig6(t, ["LRS"]), refit))
    return out


# ============================================================================ Bayes factors
def savage_dickey(log_effect_draws, prior_sd=PRIOR_SD_EFFECT):
    """BF01 for log RR = 0 from MCMC draws (Savage-Dickey density ratio). The draws come from the model's
    Normal(0, PRIOR_SD_EFFECT) prior; for another prior_sd the posterior is importance-reweighted by the
    prior ratio. KDE at 0, or a normal fit if too few draws are near 0."""
    x = np.asarray(log_effect_draws).ravel()
    w = norm.pdf(x, 0, prior_sd) / norm.pdf(x, 0, PRIOR_SD_EFFECT)
    w /= w.sum()
    kde = gaussian_kde(x, weights=w)
    bw = np.sqrt(kde.covariance[0, 0])
    if np.sum(w[np.abs(x) < 2 * bw]) * len(x) >= 200:
        dens, method = kde(0.0)[0], "KDE"
    else:
        m, v = x.mean(), x.var()
        prec = 1 / v + 1 / prior_sd**2 - 1 / PRIOR_SD_EFFECT**2
        dens, method = norm.pdf(0, m / v / prec, np.sqrt(1 / prec)), "normal approx."
    return dens / norm.pdf(0, 0, prior_sd), method


def generalized_sd(post_draws, prior_draws, null=0.0):
    """BF01 = posterior density / prior density at the null (both estimated from draws)."""
    prior_dens = gaussian_kde(prior_draws)(null)[0]
    kde = gaussian_kde(post_draws)
    bw = np.sqrt(kde.covariance[0, 0])
    if np.sum(np.abs(post_draws - null) < 2 * bw) >= 200:
        post_dens, how = kde(null)[0], "KDE"
    else:
        post_dens, how = norm.pdf(null, post_draws.mean(), post_draws.std()), "normal approx."
    return post_dens / prior_dens, f"generalized Savage-Dickey, {how}"


def period_prior_log_rr(ind_idx, rev_idx, n_eff, rng):
    """Prior draws of log(reversal / induction RR) implied by intercept ~ N(5, 2), effects ~ N(0, 2)."""
    b0 = rng.normal(5, 2, N_PRIOR)[:, None]
    e = rng.normal(0, 2, (N_PRIOR, n_eff))
    gm = np.exp(b0 + e)
    return np.log(gm[:, rev_idx].mean(1) / gm[:, ind_idx].mean(1))


def post_h0(bf01, prior):
    """Posterior probability of H0 given BF01 and its prior probability."""
    return bf01 * prior / (bf01 * prior + 1 - prior)


def fmt_bf(b):
    return "< 0.001" if b < 1e-3 else (f"{b:.2g}" if b < 100 else f"{b:.0f}")


# ============================================================================ power analysis
def _simulate(mu0, phi, n0, n1, rr):
    nb = lambda mu, ph, n: RNG.negative_binomial(1 / ph[:, None], 1 / (1 + ph[:, None] * mu[:, None]),
                                                 size=(len(mu), n))
    return nb(mu0, phi, n0), nb(mu0 * rr, phi, n1)


def posterior_hdi(y0, y1, alpha_rate=PRIOR_ALPHA_RATE):
    """95 % HDI of the rate ratio and BF01 for each simulated data set (rows of y0, y1), under the model's
    priors. Approximation (no MCMC): alpha is integrated on ALPHA_GRID using the NB likelihood at the
    group-mean MLEs plus a Laplace term; given alpha, log RR is normal and combined with its prior."""
    A = ALPHA_GRID[None, :]
    log_prior = np.log(A) - alpha_rate * A
    ll, var, logdet = 0.0, 0.0, 0.0
    sums = []
    for y in (y0, y1):
        n = y.shape[1]
        m_mle = y.mean(1)[:, None, None]
        yy = y[:, :, None].astype(float)
        ll = ll + (gammaln(yy + A[None]) - gammaln(A[None]) + A[None] * np.log(A[None] / (A[None] + m_mle))
                   + xlogy(yy, m_mle / (A[None] + m_mle))).sum(1)
        m = (y.sum(1)[:, None] + 0.5) / n
        v = (1 / m + 1 / A) / n
        var, logdet = var + v, logdet + np.log(v)
        sums.append(m)
    d = np.log(sums[1] / sums[0])
    logw = ll + 0.5 * logdet + log_prior
    w = np.exp(logw - logw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    post_var = 1 / (1 / var + 1 / PRIOR_SD_EFFECT**2)
    post_mean = d * post_var / var
    N = len(d)
    k = np.minimum((RNG.random((N, N_POST))[:, :, None] > np.cumsum(w, 1)[:, None, :]).sum(2), w.shape[1] - 1)
    rows = np.arange(N)[:, None]
    draws = np.sort(np.exp(post_mean[rows, k] + np.sqrt(post_var[rows, k]) * RNG.standard_normal((N, N_POST))), 1)
    win = int(np.floor(0.95 * N_POST))
    j = np.argmin(draws[:, win:] - draws[:, :N_POST - win], 1)
    post0 = (w * norm.pdf(0, post_mean, np.sqrt(post_var))).sum(1)
    bf01 = post0 / norm.pdf(0, 0, PRIOR_SD_EFFECT)
    pv_alt = 1 / (1 / var + 1 / ALT_SD_EFFECT**2)
    post0_alt = (w * norm.pdf(0, d * pv_alt / var, np.sqrt(pv_alt))).sum(1)
    bf01_alt = post0_alt / norm.pdf(0, 0, ALT_SD_EFFECT)
    return draws[np.arange(N), j], draws[np.arange(N), j + win], (bf01, bf01_alt)


def goals(lo, hi):
    return dict(G1_excl_null=np.mean((lo > 1) | (hi < 1)),
                G2_excl_rope=np.mean((lo > ROPE[1]) | (hi < ROPE[0])),
                G3_in_rope=np.mean((lo >= ROPE[0]) & (hi <= ROPE[1])),
                G4_precise=np.mean(hi - lo < PRECISION_WIDTH))


def simulate_goals(mu0, phi, n0, n1, rr, alpha_rate=PRIOR_ALPHA_RATE, chunk=250, return_bf=False):
    los, his, bfs = [], [], []
    for s in range(0, len(mu0), chunk):
        r = rr[s:s + chunk] if np.ndim(rr) else rr
        y0, y1 = _simulate(mu0[s:s + chunk], phi[s:s + chunk], n0, n1, r)
        lo, hi, bf = posterior_hdi(y0, y1, alpha_rate)
        los.append(lo); his.append(hi); bfs.append(bf)
    g = goals(np.concatenate(los), np.concatenate(his))
    if return_bf:
        return g, (np.concatenate([b[0] for b in bfs]), np.concatenate([b[1] for b in bfs]))
    return g


def posterior_multi(y0s, y1s, alpha_rate=PRIOR_ALPHA_RATE):
    """As posterior_hdi, for several replicates with their own baselines and a shared log RR."""
    Ag = ALPHA_GRID[None, :]
    log_prior = np.log(Ag) - alpha_rate * Ag
    ll, prec_e, num_e, logdet_info = 0.0, 0.0, 0.0, 0.0
    for y0, y1 in zip(y0s, y1s):
        vs, ms = [], []
        for y in (y0, y1):
            n = y.shape[1]
            m_mle = y.mean(1)[:, None, None]
            yy = y[:, :, None].astype(float)
            ll = ll + (gammaln(yy + Ag[None]) - gammaln(Ag[None]) + Ag[None] * np.log(Ag[None] / (Ag[None] + m_mle))
                       + xlogy(yy, m_mle / (Ag[None] + m_mle))).sum(1)
            m = (y.sum(1)[:, None] + 0.5) / n
            vs.append((1 / m + 1 / Ag) / n); ms.append(m)
        v0, v1 = vs
        V = v0 + v1
        prec_e, num_e = prec_e + 1 / V, num_e + np.log(ms[1] / ms[0]) / V
        logdet_info = logdet_info + np.log(1 / v0 + 1 / v1)
    var = 1 / prec_e
    d = num_e * var
    logdet_info = logdet_info + np.log(prec_e)
    logw = ll - 0.5 * logdet_info + log_prior
    w = np.exp(logw - logw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    pv = 1 / (1 / var + 1 / PRIOR_SD_EFFECT**2); pmn = d * pv / var
    N = len(d)
    k = np.minimum((RNG.random((N, N_POST))[:, :, None] > np.cumsum(w, 1)[:, None, :]).sum(2), w.shape[1] - 1)
    rows = np.arange(N)[:, None]
    draws = np.sort(np.exp(pmn[rows, k] + np.sqrt(pv[rows, k]) * RNG.standard_normal((N, N_POST))), 1)
    win = int(np.floor(0.95 * N_POST))
    j = np.argmin(draws[:, win:] - draws[:, :N_POST - win], 1)
    bf = (w * norm.pdf(0, pmn, np.sqrt(pv))).sum(1) / norm.pdf(0, 0, PRIOR_SD_EFFECT)
    pva = 1 / (1 / var + 1 / ALT_SD_EFFECT**2)
    bfa = (w * norm.pdf(0, d * pva / var, np.sqrt(pva))).sum(1) / norm.pdf(0, 0, ALT_SD_EFFECT)
    return draws[np.arange(N), j], draws[np.arange(N), j + win], (bf, bfa)


def simulate_multi(mu0s, phi, ns, rr, alpha_rate=PRIOR_ALPHA_RATE, chunk=250, return_bf=False):
    """mu0s: (B, N) baselines; ns: [(n0, n1)] per replicate; rr scalar or (N,)."""
    los, his, b1, b2 = [], [], [], []
    for s in range(0, len(phi), chunk):
        r = rr[s:s + chunk] if np.ndim(rr) else rr
        ys = [_simulate(mu0s[b, s:s + chunk], phi[s:s + chunk], n0, n1, r) for b, (n0, n1) in enumerate(ns)]
        lo, hi, (bf, bfa) = posterior_multi([y[0] for y in ys], [y[1] for y in ys], alpha_rate)
        los.append(lo); his.append(hi); b1.append(bf); b2.append(bfa)
    g = goals(np.concatenate(los), np.concatenate(his))
    return (g, (np.concatenate(b1), np.concatenate(b2))) if return_bf else g


THR = BF_DECISION / (1 - BF_DECISION)       # BF01 = 19: posterior P(H0) = 0.95 at even prior odds
N_SIM_POWER = 2000


def _pick(n, *arrays):
    idx = RNG.integers(0, arrays[0].size, n)
    return [a.ravel()[idx] for a in arrays]


def gen_label(name):
    """F1N -> F1, F5R2 -> R2 (as in the main figure)."""
    return name[:-1] if name.endswith("N") else "R" + name.split("R")[-1]


def simulate_power_fig5(fig5, n_sim=N_SIM_POWER):
    curves, ncurves, retro = [], [], []
    for ds in ["F5Rev", "F10Rev"]:
        data, trace = fig5[ds]
        post = trace.posterior
        names = list(post["effect"].values)
        n0 = int((data["Diet"] == "P0").sum())
        mu_all, alpha_all = np.exp(post["intercept"].values), post["alpha"].values
        for j, g in enumerate(names):
            n1 = int((data["Diet"] == g).sum())
            mu0, alpha, rr = _pick(n_sim, mu_all, alpha_all, post["rate_ratio"].isel(effect=j).values)
            phi = 1 / alpha
            gr, (bf, _) = simulate_goals(mu0, phi, n0, n1, rr, return_bf=True)
            retro.append(dict(dataset=ds, comparison=gen_label(g), n0=n0, n1=n1, P_HDI_excl1=gr["G1_excl_null"],
                              P_BF01_lt=np.mean(bf < 1 / THR), P_BF01_gt=np.mean(bf > THR), median_BF01=np.median(bf)))
            for r in RR_GRID:
                gg, (b, _) = simulate_goals(mu0, phi, n0, n1, r, return_bf=True)
                curves.append(dict(dataset=ds, comparison=gen_label(g), n0=n0, n1=n1, rr=r,
                                   P_HDI_excl1=gg["G1_excl_null"], P_HDI_in_rope=gg["G3_in_rope"],
                                   P_BF01_lt=np.mean(b < 1 / THR), P_BF01_gt=np.mean(b > THR)))
        mu0, alpha = _pick(n_sim, mu_all, alpha_all)
        phi = 1 / alpha
        for n in N_GRID:
            row = dict(dataset=ds, n=n)
            for lab, r in [("inc", TARGET_RR), ("dec", 1 / TARGET_RR), ("null", 1.0)]:
                gg, (b, _) = simulate_goals(mu0, phi, n, n, r, return_bf=True)
                row[f"P_HDI_excl1_{lab}"] = gg["G1_excl_null"]
                row[f"P_HDI_in_rope_{lab}"] = gg["G3_in_rope"]
                row[f"P_BF01_gt_{lab}"] = np.mean(b > THR)
            ncurves.append(row)
    return pd.DataFrame(curves), pd.DataFrame(ncurves), pd.DataFrame(retro)


def simulate_power_fig6(fig6, n_sim=N_SIM_POWER):
    curves, ncurves, retro, nulls = [], [], [], []
    for sheet, d in fig6.items():
        tot, post = d["total"], d["lifetime"].posterior
        ns = [(int(((tot.MF == "St") & (tot.rep == r)).sum()), int(((tot.MF == "Eu") & (tot.rep == r)).sum()))
              for r in (0, 1)]
        mu = np.exp(post["intercept"].isel(day=0).transpose("rep", "chain", "draw").values).reshape(2, -1)
        idx = RNG.integers(0, mu.shape[1], n_sim)
        mu0s = mu[:, idx]
        phi = 1 / post["alpha"].isel(day=0).values.ravel()[idx]
        rr = post["rate_ratio"].isel(day=0).values.ravel()[idx]
        nlab = f"St {ns[0][0]}+{ns[1][0]}, Eu {ns[0][1]}+{ns[1][1]}"
        gr, (bf, _) = simulate_multi(mu0s, phi, ns, rr, return_bf=True)
        _, (bf_null, _) = simulate_multi(mu0s, phi, ns, 1.0, return_bf=True)
        retro.append(dict(generation=sheet, n=nlab, P_HDI_excl1=gr["G1_excl_null"], P_HDI_in_rope=gr["G3_in_rope"],
                          P_BF01_lt=np.mean(bf < 1 / THR), P_BF01_gt=np.mean(bf > THR), median_BF01=np.median(bf),
                          null_P_BF01_gt=np.mean(bf_null > THR), null_median_BF01=np.median(bf_null)))
        nulls.append(pd.DataFrame(dict(generation=sheet, BF01=bf_null)))
        for r in RR_GRID:
            gg, (b, _) = simulate_multi(mu0s, phi, ns, r, return_bf=True)
            curves.append(dict(generation=sheet, n=nlab, rr=r, P_HDI_excl1=gg["G1_excl_null"],
                               P_HDI_in_rope=gg["G3_in_rope"], P_BF01_lt=np.mean(b < 1 / THR),
                               P_BF01_gt=np.mean(b > THR)))
        for n in N_GRID:
            row = dict(generation=sheet, n=n)
            for lab, r in [("inc", TARGET_RR), ("dec", 1 / TARGET_RR), ("null", 1.0)]:
                gg, (b, _) = simulate_multi(mu0s, phi, [(n, n)] * 2, r, return_bf=True)
                row[f"P_HDI_excl1_{lab}"] = gg["G1_excl_null"]
                row[f"P_HDI_in_rope_{lab}"] = gg["G3_in_rope"]
                row[f"P_BF01_gt_{lab}"] = np.mean(b > THR)
            ncurves.append(row)
    return pd.DataFrame(curves), pd.DataFrame(ncurves), pd.DataFrame(retro), pd.concat(nulls)


def simulate_power(fig5, fig6, outdir=POWER_DIR):
    """Run both power analyses (about 6 min) and write the CSVs the SI figures are drawn from.
    Same random stream as the paper: seed 2026, Fig. 5 first, then Fig. 6."""
    reset_rng(2026)
    outdir.mkdir(parents=True, exist_ok=True)
    c5, n5, r5 = simulate_power_fig5(fig5)
    c5.to_csv(outdir / "power_fig5_rr_curves.csv", index=False)
    n5.to_csv(outdir / "power_fig5_sample_size.csv", index=False)
    r5.to_csv(outdir / "power_fig5_observed_design.csv", index=False)
    c6, n6, r6, nu6 = simulate_power_fig6(fig6)
    c6.to_csv(outdir / "power_fig6_rr_curves.csv", index=False)
    n6.to_csv(outdir / "power_fig6_sample_size.csv", index=False)
    r6.to_csv(outdir / "power_fig6_observed_design.csv", index=False)
    nu6.to_csv(outdir / "power_fig6_null_bf01.csv", index=False)


def load_power(outdir=POWER_DIR):
    rd = lambda n: pd.read_csv(outdir / f"{n}.csv")
    return dict(c5=rd("power_fig5_rr_curves"), n5=rd("power_fig5_sample_size"), r5=rd("power_fig5_observed_design"),
                c6=rd("power_fig6_rr_curves"), n6=rd("power_fig6_sample_size"), r6=rd("power_fig6_observed_design"),
                nu6=rd("power_fig6_null_bf01"))


# ============================================================================ plotting
MM = 1 / 25.4
NATURE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5,
    "axes.linewidth": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 0.9, "legend.frameon": False,
    "legend.handlelength": 1.8, "legend.labelspacing": 0.25, "legend.borderaxespad": 0.2,
    "axes.unicode_minus": True, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
}


def use_style():
    plt.rcParams.update(NATURE)


def letter(ax, s, dx=-0.3, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def strip(ax, x, y, mean, hdi, color, rng, marker="o", s_pts=9, s_mean=22, n_label=True):
    """Data points (jittered, in front) at x - 0.1, posterior mean and 95 % HDI (gray) at x + 0.15."""
    xs = x - 0.1 + rng.uniform(-0.07, 0.07, len(y))
    ax.scatter(xs, y, s=s_pts, color=color, marker=marker, lw=0, zorder=3)
    ax.plot([x + 0.15, x + 0.15], hdi, color=HDI_GRAY, lw=2.2, solid_capstyle="round", zorder=2)
    ax.scatter([x + 0.15], [mean], s=s_mean, facecolor="white", edgecolor=HDI_GRAY, lw=1.0, marker=marker, zorder=4)
    if n_label:
        ax.text(x + 0.03, max(np.max(y), hdi[1]), f"n={len(y)}", color=color, fontsize=4.5, ha="center",
                va="bottom")


def rr_hist(ax, draws, xlim, ref=1.0, sym="RR", title=None, horizontal=False, color=RR_BLUE):
    """Posterior histogram of a rate ratio (or risk difference) with its 95 % HDI (black bar) and
    the posterior probability on each side of the null value (red line)."""
    sel = draws[(draws >= xlim[0]) & (draws <= xlim[1])]
    h = az.hdi(draws, hdi_prob=0.95)
    if horizontal:
        ax.hist(sel, bins=np.linspace(*xlim, 61), density=True, color=color, orientation="horizontal")
        ax.plot([0, 0], [max(h[0], xlim[0]), min(h[1], xlim[1])], color="black", lw=4, solid_capstyle="butt")
        ax.axhline(ref, color="red", lw=1)
        ax.set_ylim(*xlim)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    else:
        ax.hist(sel, bins=np.linspace(*xlim, 61), density=True, color=color)
        ax.plot([max(h[0], xlim[0]), min(h[1], xlim[1])], [0, 0], color="black", lw=3, solid_capstyle="butt")
        ax.axvline(ref, color="red", lw=1)
        ax.set_xlim(*xlim)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    ax.text(0.98, 0.95, f"Pr({sym} > {ref:g}) = {100 * np.mean(draws > ref):.1f}%\n"
                        f"Pr({sym} < {ref:g}) = {100 * np.mean(draws < ref):.1f}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=4.5, color=PR_COLOR)
    if title:
        ax.set_title(title, fontsize=5.5, pad=2)


def bf_panel(ax, bf01, bf01_alt=None, title=None):
    """Posterior probability of H0 as a function of its prior probability (BARG Fig. 2 style)."""
    p = np.linspace(0, 1, 501)
    ax.plot(p, post_h0(bf01, p), color=BF_BLUE, lw=1.2)
    if bf01_alt is not None:
        ax.plot(p, post_h0(bf01_alt, p), color=BF_BLUE, lw=0.8, ls="--", alpha=0.6)
    hi, lo = BF_DECISION, 1 - BF_DECISION
    p_hi = hi / (hi + bf01 * (1 - hi))
    p_lo = lo / (lo + bf01 * (1 - lo))
    ax.axhline(hi, color="darkgreen", ls=(0, (3, 3)), lw=0.6)
    ax.axhline(lo, color="firebrick", ls=(0, (3, 3)), lw=0.6)
    ax.plot([p_hi, 1], [hi, hi], color="darkgreen", lw=1.8, solid_capstyle="butt")
    ax.plot([0, p_lo], [lo, lo], color="firebrick", lw=1.8, solid_capstyle="butt")
    txt = f"BF$_{{01}}$ = {fmt_bf(bf01)}"
    if bf01_alt is not None:
        txt += f"\nsensitivity: {fmt_bf(bf01_alt)}"
    txt += (f"\npost > 0.95 if prior $\\geq$ {p_hi:.2f}" if bf01 > 1 else f"\npost < 0.05 if prior $\\leq$ {p_lo:.2f}")
    ax.text(0.95 if bf01 > 1 else 0.05, 0.3 if bf01 > 1 else 0.85, txt, transform=ax.transAxes, fontsize=5,
            ha="right" if bf01 > 1 else "left", va="center")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("Prior probability of H0")
    ax.set_ylabel("Posterior probability of H0")
    if title:
        ax.set_title(title, fontsize=6)


# ---------------------------------------------------------------------------- power figures (SI 14, 15)
IND_COLS = ["#9ecae1", "#6baed6", "#4292c6", "#2171b5", "#08519c"]
REV_COLS = ["#fd8d3c", "#e6550d", "#c2410c", "#8c2d04"]
GEN_COLS = {"F5R1": "#0072B2", "F5R2": "#D55E00", "F5R3": "#009E73"}
RR_TICKS = [0.5, 0.67, 0.8, 1, 1.25, 1.5, 2]


def _rr_axis(ax, rope=False):
    ax.set_xscale("log")
    ax.set_xticks(RR_TICKS, [f"{t:g}" for t in RR_TICKS])
    ax.minorticks_off()
    ax.set_xlim(RR_GRID[0], RR_GRID[-1])
    ax.axvline(1, color="0.6", lw=0.5, zorder=0)
    if rope:
        ax.axvspan(0.9, 1 / 0.9, color="0.9", lw=0, zorder=0)


def _prob_axis(ax, label="Probability"):
    ax.set_ylim(-0.02, 1.02)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.axhline(0.8, color="0.6", lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax.set_ylabel(label)


def _ptitle(ax, text, pad=4):
    ax.set_title(text, loc="left", fontsize=6.5, pad=pad)


def plot_power_fig5(curves, ncurves, retro):
    """Supplementary Fig. 14 (power analysis for Fig. 5)."""
    pad5 = 17
    fig, axes = plt.subplots(2, 3, figsize=(183 * MM, 118 * MM),
                             gridspec_kw=dict(width_ratios=[1, 1, 0.9], hspace=0.78, wspace=0.42))
    titles = {"F5Rev": "Five generations on $\\it{Novosphingobium}$ (Fig. 5b)",
              "F10Rev": "Ten generations on $\\it{Novosphingobium}$ (Fig. 5c)"}
    for row, ds in enumerate(["F5Rev", "F10Rev"]):
        cu, nc, re = curves[curves.dataset == ds], ncurves[ncurves.dataset == ds], retro[retro.dataset == ds]
        comps = list(re.comparison)
        ind = [c for c in comps if c.startswith("F")]
        rev = [c for c in comps if c.startswith("R")]
        cols = dict(zip(ind, IND_COLS[-len(ind):])) | dict(zip(rev, REV_COLS[:len(rev)]))
        ax = axes[row, 0]
        for c in comps:
            d = cu[cu.comparison == c]
            ax.plot(d.rr, d.P_HDI_excl1, color=cols[c], label=f"{c}/P0")
        _rr_axis(ax); _prob_axis(ax)
        ax.set_xlabel("True rate ratio (generation/P0)")
        ax.legend(ncol=1, loc="lower left", handlelength=1.2, fontsize=5, labelspacing=0.15)
        _ptitle(ax, "95% HDI excludes RR = 1 (observed $n$)", pad=pad5)
        bb = ax.get_position()
        fig.text(0.07, bb.y1 + 0.075, titles[ds], fontsize=7, fontweight="bold", va="bottom")
        ax = axes[row, 1]
        ax.plot(nc.n, nc.P_HDI_excl1_inc, color="black", label=f"Detect RR = {TARGET_RR:g}")
        ax.plot(nc.n, nc.P_HDI_excl1_dec, color="black", ls=(0, (4, 1.5)), label=f"Detect RR = {1 / TARGET_RR:.2f}")
        ax.plot(nc.n, nc.P_BF01_gt_null, color="#009E73", label="BF$_{01}$ > 19, RR = 1")
        ax.plot(nc.n, nc.P_HDI_in_rope_null, color="0.45", ls=(0, (1, 1)), label="ROPE, RR = 1")
        nmin = int(re.n1.min())
        ax.axvspan(nmin, int(re.n1.max()), color="0.92", lw=0, zorder=0)
        ax.text((nmin + N_GRID[-1]) / 2, 0.5, "observed $n$", ha="center", va="center", fontsize=5.5, color="0.4",
                rotation=90)
        _prob_axis(ax); ax.set_xlabel("Mothers per group")
        _ptitle(ax, "Sample size (equal groups)", pad=pad5)
        ax.set_xlim(N_GRID[0], N_GRID[-1])
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=5, handlelength=1.8,
                  columnspacing=0.8, handletextpad=0.4, borderaxespad=0.15)
        ax = axes[row, 2]
        x = np.arange(len(comps))
        ax.plot(x, re.P_HDI_excl1, "o", ms=3.2, color="black", label="95% HDI excludes 1")
        ax.plot(x, re.P_BF01_lt, "v", ms=3.4, color="#D55E00", label="BF$_{01}$ < 1/19 (difference)")
        ax.plot(x, re.P_BF01_gt, "^", ms=3.4, mfc="white", color="#009E73", mew=0.7,
                label="BF$_{01}$ > 19 (no difference)")
        ax.set_xticks(x, comps)
        for lbl, c in zip(ax.get_xticklabels(), comps):
            lbl.set_color(cols[c])
        ax.set_xlim(-0.6, len(comps) - 0.4)
        _prob_axis(ax)
        ax.set_xlabel("Generation compared with P0")
        ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=5, handletextpad=0.3)
        _ptitle(ax, "Observed design, effect from posterior", pad=pad5)
        for a, l in zip(axes[row], "abc" if row == 0 else "def"):
            letter(a, l, dy=1.13)
    return fig


def plot_power_fig6(curves, ncurves, retro, nulls, observed):
    """Supplementary Fig. 15 (power analysis for the lifetime comparisons of Fig. 6).
    observed: {generation: observed BF01 of the lifetime model}."""
    fig, axes = plt.subplots(2, 3, figsize=(183 * MM, 112 * MM), gridspec_kw=dict(hspace=0.75, wspace=0.42))
    gens = list(retro.generation)
    lab = {g: f"{g} (St {r.n.split('St ')[1].split(',')[0]}, Eu {r.n.split('Eu ')[1]})"
           for g, r in retro.set_index("generation").iterrows()}
    dash, dot = (0, (4, 1.5)), (0, (1, 1))
    ax = axes[0, 0]
    for g in gens:
        d = curves[curves.generation == g]
        ax.plot(d.rr, d.P_HDI_excl1, color=GEN_COLS[g])
        ax.plot(d.rr, d.P_BF01_lt, color=GEN_COLS[g], ls=dash)
    _rr_axis(ax); _prob_axis(ax)
    ax.set_xlabel("True rate ratio (Eu/St)")
    ax.legend([Line2D([], [], color="black"), Line2D([], [], color="black", ls=dash)],
              ["95% HDI excludes 1", "BF$_{01}$ < 1/19"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              fontsize=5, columnspacing=1.0, handlelength=2.0)
    _ptitle(ax, "Detecting a difference (observed $n$)\n")
    ax = axes[0, 1]
    for g in gens:
        d = curves[curves.generation == g]
        ax.plot(d.rr, d.P_BF01_gt, color=GEN_COLS[g])
        ax.plot(d.rr, d.P_HDI_in_rope, color=GEN_COLS[g], ls=dot)
    _rr_axis(ax, rope=True); _prob_axis(ax)
    _ptitle(ax, "Supporting no difference (observed $n$)")
    ax.set_xlabel("True rate ratio (Eu/St)")
    ax.legend([Line2D([], [], color="black"), Line2D([], [], color="black", ls=dot)],
              ["BF$_{01}$ > 19", "95% HDI inside ROPE"], loc="upper left", fontsize=5)
    ax = axes[0, 2]
    bins = np.linspace(0, 1.8, 46)
    for g in gens:
        v = np.log10(nulls.loc[nulls.generation == g, "BF01"].values)
        ax.hist(v, bins=bins, histtype="step", color=GEN_COLS[g], lw=0.8, density=True)
        ax.axvline(np.log10(observed[g]), color=GEN_COLS[g], lw=0.8, ls=dash)
    ax.axvline(np.log10(THR), color="0.4", lw=0.5)
    ax.set_xlim(0, 1.8)
    ax.set_xticks([0, 1, np.log10(50)], ["1", "10", "50"])
    _ptitle(ax, "Bayes factors expected if RR = 1")
    ax.set_xlabel("BF$_{01}$ expected if RR = 1")
    ax.set_ylabel("Density")
    ax.legend([Line2D([], [], color="0.3", ls=dash), Line2D([], [], color="0.4", lw=0.5)],
              ["observed BF$_{01}$", "BF$_{01}$ = 19"], loc="upper left", fontsize=5)
    ax = axes[1, 0]
    for g in gens:
        d = ncurves[ncurves.generation == g]
        ax.plot(d.n, d.P_HDI_excl1_inc, color=GEN_COLS[g])
        ax.plot(d.n, d.P_HDI_excl1_dec, color=GEN_COLS[g], ls=dash)
    _prob_axis(ax)
    ax.set_xlabel("Mothers per mouth form and replicate"); ax.set_xlim(N_GRID[0], N_GRID[-1])
    _ptitle(ax, "Sample size: 95% HDI excludes 1")
    ax.legend([Line2D([], [], color="black"), Line2D([], [], color="black", ls=dash)],
              [f"RR = {TARGET_RR:g}", f"RR = {1 / TARGET_RR:.2f}"], loc="lower right", fontsize=5)
    ax = axes[1, 1]
    for g in gens:
        d = ncurves[ncurves.generation == g]
        ax.plot(d.n, d.P_BF01_gt_null, color=GEN_COLS[g])
        ax.plot(d.n, d.P_HDI_in_rope_null, color=GEN_COLS[g], ls=dot)
    _prob_axis(ax)
    ax.set_xlabel("Mothers per mouth form and replicate"); ax.set_xlim(N_GRID[0], N_GRID[-1])
    ax.legend([Line2D([], [], color="black"), Line2D([], [], color="black", ls=dot)],
              ["BF$_{01}$ > 19", "HDI in ROPE"], loc="lower right", fontsize=5, handlelength=1.6)
    _ptitle(ax, "Sample size: supporting RR = 1")
    ax = axes[1, 2]
    x = np.arange(len(gens))
    ax.plot(x - 0.12, retro.P_HDI_excl1, "o", ms=3.2, color="black", label="95% HDI excludes 1")
    ax.plot(x, retro.P_BF01_lt, "v", ms=3.4, color="#D55E00", label="BF$_{01}$ < 1/19")
    ax.plot(x + 0.12, retro.null_P_BF01_gt, "^", ms=3.4, mfc="white", color="#009E73", mew=0.7,
            label="BF$_{01}$ > 19 if RR = 1")
    ax.set_xticks(x, gens)
    for lbl, g in zip(ax.get_xticklabels(), gens):
        lbl.set_color(GEN_COLS[g])
    ax.set_xlim(-0.6, len(gens) - 0.4)
    _prob_axis(ax)
    ax.set_xlabel("Reversal generation")
    _ptitle(ax, "Observed design")
    ax.legend(loc="upper left", fontsize=5, handletextpad=0.3)
    fig.legend(handles=[Line2D([], [], color=GEN_COLS[g], label=lab[g]) for g in gens], loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.955), fontsize=6,
               title="Lifetime reproductive success, Eu vs St mothers (both replicates; Fig. 6c,f,i)",
               title_fontsize=6.5, columnspacing=1.5)
    for a, l in zip(axes.ravel(), "abcdef"):
        letter(a, l)
    return fig
