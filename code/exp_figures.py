"""
exp_figures.py -- Bayes factors and matplotlib versions of the data panels of main Figs. 5 and 6.

  bayes_factors_fig5(...)         Savage-Dickey BF01 of every comparison in Fig. 5
  bayes_factors_fig6(...)         Savage-Dickey BF01 (and the N(0, 0.5) sensitivity) of Fig. 6
  plot_fig5_line(...)             one row of Fig. 5 (b,d,f or c,e,g)
  plot_fig6_generation(...)       one row of Fig. 6 (b-d, e-g or h-j)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import arviz as az

import exp_stats as E
from exp_stats import (COL_ST, COL_EU, EXPOSURE, MM, strip, rr_hist, bf_panel, letter, fmt_gen, day_label)

# ============================================================================ Bayes factors
def bayes_factors_fig5(fig5, seed=7):
    """BF01 of every comparison in Fig. 5 (as data/reference/bayes_factors_fig5.csv).
    Prior draws of the period ratios use one random stream (seed 7), F5Rev first, then F10Rev, as in the
    paper."""
    rng = np.random.default_rng(seed)
    rows = []
    for ds in ["F5Rev", "F10Rev"]:
        data, trace = fig5[ds]
        treatments, ind_idx, rev_idx = E.fig5_design(data)
        post = trace.posterior
        for j, g in enumerate(treatments[1:]):
            eff = post["effects"].isel(effect=j).values
            bf, how = E.savage_dickey(eff)
            bf_alt, _ = E.savage_dickey(eff, E.ALT_SD_EFFECT)
            rr = post["rate_ratio"].isel(effect=j).values.ravel()
            h = az.hdi(rr, hdi_prob=0.95)
            rows.append(dict(figure=f"induction_{ds}", comparison=f"{fmt_gen(g)}/P0", estimate=rr.mean(),
                             hdi_low=h[0], hdi_high=h[1], BF01=bf, BF01_altprior=bf_alt, method=how))
        lr = np.log(post["reversal_vs_induction_rr"].values.ravel())
        bf, how = E.generalized_sd(lr, E.period_prior_log_rr(ind_idx, rev_idx, len(treatments) - 1, rng))
        h = az.hdi(np.exp(lr), hdi_prob=0.95)
        rows.append(dict(figure=f"period_avg_comparison_{ds}", comparison="reversal/induction",
                         estimate=np.exp(lr).mean(), hdi_low=h[0], hdi_high=h[1], BF01=bf, BF01_altprior=np.nan,
                         method=how))
    df = pd.DataFrame(rows)
    df[["estimate", "hdi_low", "hdi_high"]] = df[["estimate", "hdi_low", "hdi_high"]].round(4)
    return df


def bayes_factors_fig6(fig6):
    """BF01 for RR(Eu/St) = 1 per day and over the lifetime, with the N(0, 0.5) sensitivity prior."""
    rows = []
    for sheet, d in fig6.items():
        for model, days in [("daily", d["days"]), ("lifetime", ["LRS"])]:
            post = d[model].posterior
            for i, day in enumerate(days):
                eff = post["effect_eu"].isel(day=i).values
                bf, how = E.savage_dickey(eff)
                bf_alt, _ = E.savage_dickey(eff, E.ALT_SD_EFFECT)
                rr = np.exp(eff).ravel()
                h = az.hdi(rr, hdi_prob=0.95)
                rows.append(dict(dataset=sheet if model == "daily" else f"{sheet} lifetime",
                                 comparison=f"Eu/St {day_label(day) if day != 'LRS' else 'LRS'}",
                                 rr_mean=rr.mean(), rr_hdi_low=h[0], rr_hdi_high=h[1], BF01=bf, BF01_altprior=bf_alt,
                                 method=how))
    return pd.DataFrame(rows)


# ============================================================================ Fig. 5
def fig5_ranges(fig5):
    """Shared axis ranges of the F5Rev and F10Rev rows (as in the paper)."""
    vals = []
    for data, trace in fig5.values():
        p = trace.posterior
        vals += [data["Total"], np.percentile(np.exp(p["intercept"] + p["effects"]).values, 99.9, axis=(0, 1)),
                 np.percentile(np.exp(p["intercept"]).values, 99.9),
                 np.percentile(p["induction_period_mean"].values, 99.9),
                 np.percentile(p["reversal_period_mean"].values, 99.9)]
    v = np.concatenate([np.ravel(np.asarray(a, float)) for a in vals])
    lo, hi = v.min(), v.max()
    ylim_lrs = (lo - 0.06 * (hi - lo), hi + 0.21 * (hi - lo))
    rr_gen = np.concatenate([t.posterior["rate_ratio"].values.ravel() for _, t in fig5.values()])
    xlim_rr = (max(0.0, np.percentile(rr_gen, 1) - 0.2), np.percentile(rr_gen, 99) + 0.2)
    rrs = np.concatenate([t.posterior["reversal_vs_induction_rr"].values.ravel() for _, t in fig5.values()])
    ylim_period = (min(0.95, np.percentile(rrs, 0.5) - 0.03), np.percentile(rrs, 99.5) + 0.03)
    return ylim_lrs, xlim_rr, ylim_period


def plot_fig5_line(line, data, trace, ranges, bf01, letters="bdf"):
    """LRS per generation with rate ratios vs P0 | induction vs reversal period with their ratio | Bayes factor."""
    ylim_lrs, xlim_rr, ylim_period = ranges
    treatments, ind_idx, rev_idx = E.fig5_design(data)
    post = trace.posterior
    comps = treatments[1:]
    title = "F5 reversal line" if line == "F5Rev" else "F10 reversal line"
    fig = plt.figure(figsize=(183 * MM, 80 * MM))
    outer = fig.add_gridspec(1, 5, width_ratios=[2.3, 0.95, 1.25, 0.55, 1.15], wspace=0.45,
                             left=0.06, right=0.98, bottom=0.12, top=0.9)
    # --- LRS per generation
    ax = fig.add_subplot(outer[0])
    dists = [np.exp(post["intercept"]).values.ravel()] + \
            [np.exp(post["intercept"] + post["effects"]).isel(effect=i).values.ravel() for i in range(len(comps))]
    jit = np.random.default_rng(0)
    for i, (t, d) in enumerate(zip(treatments, dists)):
        y = data.loc[data["Diet"] == t, "Total"].values
        strip(ax, i + 1, y, d.mean(), az.hdi(d, hdi_prob=0.95), COL_ST if t == "P0" else COL_EU, jit)
    end = "F10N" if "F10N" in treatments else "F5N"
    ax.axvspan(treatments.index("F1N") + 0.5, treatments.index(end) + 1.5, color=EXPOSURE, zorder=0)
    ax.set_xticks(range(1, len(treatments) + 1), [fmt_gen(t) for t in treatments])
    ax.set_xlim(0.5, len(treatments) + 0.5)
    ax.set_ylim(*ylim_lrs)
    ax.set_xlabel("Generations")
    ax.set_ylabel("Total counts (LRS)")
    ax.legend(handles=[Patch(color=EXPOSURE, label="Exposure to Novosphingobium")], loc="upper left")
    ax.set_title(f"{title}: LRS per generation", loc="left", fontsize=7)
    letter(ax, letters[0], dx=-0.12)
    # --- rate ratios vs P0
    sub = outer[1].subgridspec(len(comps), 1, hspace=1.1)
    for i, g in enumerate(comps):
        a = fig.add_subplot(sub[i])
        rr_hist(a, post["rate_ratio"].isel(effect=i).values.ravel(), xlim_rr)
        a.set_title(f"Rate ratio {fmt_gen(g)}/P0", fontsize=5.5, pad=1)
        if i < len(comps) - 1:
            a.set_xticklabels([])
    # --- induction vs reversal period
    ax = fig.add_subplot(outer[2])
    ind_g = [t for t in comps if t.endswith("N")]
    rev_g = [t for t in comps if "R" in t]
    jit = np.random.default_rng(0)
    for x, gens, key, col in [(1, ind_g, "induction_period_mean", COL_EU), (2, rev_g, "reversal_period_mean", COL_ST)]:
        v = post[key].values.ravel()
        y = data.loc[data["Diet"].isin(gens), "Total"].values
        strip(ax, x, y, v.mean(), az.hdi(v, hdi_prob=0.95), col, jit, n_label=False)
        ax.text(x, ylim_lrs[1] * 0.97, ", ".join(fmt_gen(t) for t in gens) + f"\nn={len(y)}", color=col,
                fontsize=4.5, ha="center", va="top")
    ax.axvspan(1.5, 2.5, color="0.92", zorder=0)
    ax.set_xticks([1, 2], ["Induction\n(Novo-\nsphingobium)", "Reversal\n(E. coli\nOP50)"], fontsize=5)
    ax.set_xlim(0.5, 2.5)
    ax.set_ylim(*ylim_lrs)
    ax.set_ylabel("Total counts (LRS)")
    ax.set_title("Induction vs reversal", loc="left", fontsize=7)
    letter(ax, letters[1], dx=-0.4)
    a = fig.add_subplot(outer[3])
    rr_hist(a, post["reversal_vs_induction_rr"].values.ravel(), ylim_period, horizontal=True)
    a.set_ylabel("Rate ratio (reversal / induction)")
    # --- Bayes factor
    ax = fig.add_subplot(outer[4])
    bf_panel(ax, bf01, title="Reversal vs induction\nH0: RR = 1")
    letter(ax, letters[2], dx=-0.35)
    return fig


# ============================================================================ Fig. 6
def fig6_ranges(fig6):
    def tops(trace):
        p = trace.posterior
        return np.percentile(np.concatenate([np.exp(p["intercept"]).values.ravel(),
                                             np.exp(p["intercept"] + p["effect_eu"]).values.ravel()]), 99.9)

    def rng(values):
        v = np.concatenate([np.ravel(np.asarray(a, float)) for a in values])
        v = v[np.isfinite(v)]
        lo, hi = v.min(), v.max()
        return lo - 0.05 * (hi - lo), hi + 0.12 * (hi - lo)

    daily, total = [], []
    for d in fig6.values():
        daily += [d["data"][d["days"]].values, tops(d["daily"])]
        total += [d["total"]["LRS"].values, tops(d["lifetime"])]
    return rng(daily), rng(total)


def plot_fig6_generation(sheet, d, ranges, bf01, bf01_alt, letters="bcd"):
    """Daily brood of St and Eu mothers (circles: replicate 1, diamonds: replicate 2) with the daily RR(Eu/St) |
    lifetime brood with its RR | Bayes factor for RR = 1 (solid: model prior; dashed: N(0, 0.5) sensitivity)."""
    ylim_daily, ylim_total = ranges
    data, days, tot = d["data"], d["days"], d["total"]
    fig = plt.figure(figsize=(183 * MM, 72 * MM))
    outer = fig.add_gridspec(1, 5, width_ratios=[2.0, 0.9, 0.85, 0.45, 1.1], wspace=0.5,
                             left=0.06, right=0.98, bottom=0.13, top=0.9)
    markers = ["o", "D"]
    # --- daily
    ax = fig.add_subplot(outer[0])
    post = d["daily"].posterior
    jit = np.random.default_rng(0)
    for i, day in enumerate(days):
        for j, mf in enumerate(["St", "Eu"]):
            for r in (0, 1):
                lm = post["intercept"].isel(rep=r, day=i) + (post["effect_eu"].isel(day=i) if mf == "Eu" else 0)
                mu = np.exp(lm).values.ravel()
                y = data.loc[(data["MF"] == mf) & (data["rep"] == r), day].dropna().values
                strip(ax, i * 4.5 + 1 + 2 * j + r, y, mu.mean(), az.hdi(mu, hdi_prob=0.95),
                      COL_ST if mf == "St" else COL_EU, jit, marker=markers[r], s_pts=6, n_label=(i == 0))
        if i % 2 == 1:
            ax.axvspan(i * 4.5 + 0.4, i * 4.5 + 4.9, color="0.92", zorder=0)
    ax.set_xticks([i * 4.5 + 2.65 for i in range(len(days))], [day_label(x) for x in days])
    ax.set_xlim(0.4, 0.4 + 4.5 * len(days))
    ax.set_ylim(*ylim_daily)
    ax.set_ylabel("Brood size")
    ax.set_title(f"{sheet}: daily brood size", loc="left", fontsize=7)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", color=COL_ST, ms=3, label="Non-predatory (St)"),
                       Line2D([], [], ls="", marker="o", color=COL_EU, ms=3, label="Predatory (Eu)"),
                       Line2D([], [], ls="", marker="o", color="0.4", ms=3, label="Replicate 1"),
                       Line2D([], [], ls="", marker="D", color="0.4", ms=3, label="Replicate 2")],
              loc="upper right", fontsize=4.5, ncol=2)
    letter(ax, letters[0], dx=-0.14)
    sub = outer[1].subgridspec(len(days), 1, hspace=1.1)
    for i, day in enumerate(days):
        a = fig.add_subplot(sub[i])
        rr_hist(a, post["rate_ratio"].isel(day=i).values.ravel(), (0, 2))
        a.set_title(f"Rate ratio Eu/St, {day_label(day)}", fontsize=5.5, pad=1)
        if i < len(days) - 1:
            a.set_xticklabels([])
    # --- lifetime
    ax = fig.add_subplot(outer[2])
    post = d["lifetime"].posterior
    jit = np.random.default_rng(0)
    for j, mf in enumerate(["St", "Eu"]):
        for r in (0, 1):
            lm = post["intercept"].isel(rep=r, day=0) + (post["effect_eu"].isel(day=0) if mf == "Eu" else 0)
            mu = np.exp(lm).values.ravel()
            y = tot.loc[(tot["MF"] == mf) & (tot["rep"] == r), "LRS"].values
            strip(ax, 1 + 2 * j + r, y, mu.mean(), az.hdi(mu, hdi_prob=0.95), COL_ST if mf == "St" else COL_EU,
                  jit, marker=markers[r], s_pts=6, n_label=False)
    ax.axvspan(2.5, 4.5, color="0.92", zorder=0)
    ax.set_xticks([1.6, 3.6], [f"St\nn={int((tot.MF == 'St').sum())}", f"Eu\nn={int((tot.MF == 'Eu').sum())}"])
    for lbl, c in zip(ax.get_xticklabels(), [COL_ST, COL_EU]):
        lbl.set_color(c)
    ax.set_xlim(0.4, 4.6)
    ax.set_ylim(*ylim_total)
    ax.set_ylabel("Lifetime reproductive success")
    ax.set_title("Lifetime", loc="left", fontsize=7)
    letter(ax, letters[1], dx=-0.45)
    a = fig.add_subplot(outer[3])
    rr_hist(a, post["rate_ratio"].isel(day=0).values.ravel(), (0, 2), horizontal=True)
    a.set_ylabel("Rate ratio Eu/St")
    # --- Bayes factor
    ax = fig.add_subplot(outer[4])
    bf_panel(ax, bf01, bf01_alt, title="Lifetime: Eu vs St\nH0: RR = 1")
    letter(ax, letters[2], dx=-0.35)
    return fig
