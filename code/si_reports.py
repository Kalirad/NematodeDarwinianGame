"""
si_reports.py -- model diagrams, MCMC trace plots and posterior summary tables of the experimental fits
(Supplementary Figs. 3-13 and Supplementary Tables of the posterior summaries).

"""
from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.stats import norm, nbinom
import arviz as az

from exp_stats import fmt_gen, day_label

MM = 1 / 25.4
NATURE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7,
    "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.5, "axes.edgecolor": "black", "axes.labelcolor": "black", "text.color": "black",
    "xtick.color": "black", "ytick.color": "black", "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "lines.linewidth": 0.75, "legend.frameon": False, "legend.handlelength": 1.6,
    "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3, "axes.unicode_minus": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
}
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#999999"]
CHAIN_LS = ["-", (0, (4, 1.5)), (0, (1, 1)), (0, (4, 1, 1, 1))]
PNG_DPI = 300

# symbols of the model parameters
SYM_FIG5 = {"intercept": r"$\beta_0$", "effects": r"$\beta_g$", "alpha": r"$\alpha$",
            "rate_ratio": r"$\mathrm{RR}_g$", "gen_mean": r"$m_g$", "induction_period_mean": r"$m_I$",
            "reversal_period_mean": r"$m_V$", "reversal_vs_induction_rr": r"$m_V/m_I$"}
SYM_FIG6_DAILY = {"intercept": r"$\beta_{0,rd}$", "effect_eu": r"$\beta_{1,d}$", "alpha": r"$\alpha_d$",
                  "rate_ratio": r"$\mathrm{RR}_d$"}
SYM_FIG6_TOTAL = {"intercept": r"$\beta_{0,r}$", "effect_eu": r"$\beta_1$", "alpha": r"$\alpha$",
                  "rate_ratio": r"$\mathrm{RR}$"}


# ============================================================================= Kruschke diagrams
INK, SHADE = "#222222", "#9ECFE3"
IW, IH = 1.7, 0.95          # icon width / height (axis units)


class Kruschke:
    """Kruschke-style diagram drawn in layout units; the canvas is scaled by S (7 units -> 117 mm)."""
    S = 0.66
    FS_SYM, FS_PAR, FS_NAME, FS_IDX, FS_TILDE, FS_DEF = 7, 6, 5.5, 5.5, 8, 6
    LW, LW_CURVE = 0.5, 0.6
    DEF_LINE = 0.30

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w * self.S, h * self.S))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w); self.ax.set_ylim(0, h); self.ax.axis("off")

    def icon(self, cx, cy, kind, name, params):
        ax, ink = self.ax, INK
        x0, y0 = cx - IW / 2, cy - IH / 2
        base = y0 + 0.30
        X = lambda u: x0 + 0.08 * IW + u * 0.84 * IW
        Y = lambda v: base + v * (IH - 0.52)
        ax.plot([X(-0.02), X(1.02)], [base, base], color=ink, lw=self.LW)
        u = np.linspace(0, 1, 200)
        arrow = dict(arrowstyle="<->", lw=0.4, color=ink, shrinkA=0, shrinkB=0, mutation_scale=4)
        if kind in ("normal", "halfnormal", "exponential"):
            v = {"normal": norm.pdf(u, 0.5, 0.15), "halfnormal": norm.pdf(u, 0, 0.38),
                 "exponential": np.exp(-u * 4.2)}[kind]
            v = v / v.max()
            ax.fill_between(X(u), base, Y(v), color=SHADE, lw=0)
            ax.plot(X(u), Y(v), color=ink, lw=self.LW_CURVE)
            hv = np.exp(-0.5)
            if kind == "normal":
                ax.plot([X(0.5)] * 2, [base - 0.03, base + 0.03], color=ink, lw=self.LW)
                ax.annotate("", (X(0.65), Y(hv)), (X(0.5), Y(hv)), arrowprops=arrow)
            if kind == "halfnormal":
                ax.annotate("", (X(0.38), Y(hv)), (X(0.0), Y(hv)), arrowprops=arrow)
        else:
            k = np.arange(0, 15); p = nbinom.pmf(k, 2.2, 2.2 / (2.2 + 4.5))
            p = p / p.max(); uk = (k + 0.5) / len(k)
            ax.vlines(X(uk), base, Y(p), color=SHADE, lw=2.0)
            ax.plot(X(uk), Y(p), "o", ms=1.4, color=ink)
        ax.text(cx, y0 + IH - 0.02, name, ha="center", va="top", fontsize=self.FS_NAME, style="italic",
                color="#444444")
        for txt, (pu, pv) in params:
            ax.text(X(pu), base + pv * (IH - 0.52) if pv >= 0 else base - 0.05, txt,
                    ha="center", va="top" if pv < 0 else "center", fontsize=self.FS_PAR)
        return dict(top=(cx, y0 + IH), bottom=(cx, y0 + 0.08), left=(x0, cy), right=(x0 + IW, cy))

    def normal(self, cx, cy, m, s, name="normal"):
        return self.icon(cx, cy, "normal", name, [(m, (0.5, -1)), (s, (0.73, np.exp(-0.5) + 0.13))])

    def exponential(self, cx, cy, rate):
        return self.icon(cx, cy, "exponential", "exponential", [(rate, (0.42, 0.55))])

    def negbinomial(self, cx, cy, mu, alpha):
        return self.icon(cx, cy, "negbinomial", "negative binomial", [(mu, (0.33, -1)), (alpha, (0.78, 0.55))])

    def text(self, x, y, s, fs=None, **kw):
        self.ax.text(x, y, s, ha="center", va="center", fontsize=fs or self.FS_SYM, **kw)
        return dict(top=(x, y + 0.14), bottom=(x, y - 0.14), left=(x, y), right=(x, y))

    def arrow(self, p0, p1, sym, idx=None, rad=0.0, sym_side=-1):
        self.ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=5, lw=self.LW, color=INK,
                                          connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))
        mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        self.ax.text(mx + sym_side * 0.13, my, sym, ha="center", va="center",
                     fontsize=self.FS_TILDE if sym == "~" else self.FS_SYM)
        if idx:
            self.ax.text(mx - sym_side * 0.10, my, idx, ha="left" if sym_side < 0 else "right",
                         va="center", fontsize=self.FS_IDX, color="#444444")

    def defs(self, lines, title="definitions", top=0.45, ncol=1):
        nrow = -(-len(lines) // ncol)
        L = self.DEF_LINE
        h = 0.18 + L * nrow + (L if title else 0)
        x, w, y = 0.2, self.w - 0.4, top - h
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                         fc="#F6F6F6", ec="#888888", lw=0.4, ls=(0, (3, 2))))
        y0 = top - 0.09 - L / 2
        if title:
            self.ax.text(x + 0.15, y0, title, ha="left", va="center", fontsize=self.FS_NAME, style="italic",
                         color="#444444")
            y0 -= L
        for i, ln in enumerate(lines):
            c, r = divmod(i, nrow)
            self.ax.text(x + 0.15 + c * w / ncol, y0 - r * L, ln, ha="left", va="center", fontsize=self.FS_DEF)
        bottom = y - 0.12
        self.ax.set_ylim(bottom, self.h)
        self.fig.set_size_inches(self.w * self.S, (self.h - bottom) * self.S)


def _nb_core(k, top_y, b0, b1, a, link, y, b0_idx, b1_idx, a_idx, y_idx, priors_b0=("5", "2")):
    """Shared layout of the NB regressions: three priors -> parameters -> log link -> NB -> data."""
    xs = (1.35, 3.45, 5.55)
    n0 = k.normal(xs[0], top_y, priors_b0[0], priors_b0[1])
    n1 = k.normal(xs[1], top_y, "0", "2")
    ne = k.exponential(xs[2], top_y, "1")
    py = top_y - 1.25
    t0, t1, ta = k.text(xs[0], py, b0), k.text(xs[1], py, b1), k.text(xs[2], py, a)
    k.arrow(n0["bottom"], t0["top"], "~", b0_idx)
    k.arrow(n1["bottom"], t1["top"], "~", b1_idx)
    k.arrow(ne["bottom"], ta["top"], "~", a_idx)
    ly = py - 0.95
    tl = k.text((xs[0] + xs[1]) / 2, ly, link)
    k.arrow(t0["bottom"], (tl["top"][0] - 0.35, tl["top"][1]), "=", sym_side=-1)
    k.arrow(t1["bottom"], (tl["top"][0] + 0.35, tl["top"][1]), "=", sym_side=1)
    nby = ly - 1.15
    nb = k.negbinomial(3.45, nby, r"$\mu$", r"$\alpha$")
    k.arrow(tl["bottom"], (nb["top"][0] - 0.43, nb["top"][1]), "", rad=0.0)
    k.arrow(ta["bottom"], (nb["top"][0] + 0.5, nb["top"][1]), "", rad=0.0)
    ty = nby - 1.0
    td = k.text(3.45, ty, y)
    k.arrow(nb["bottom"], td["top"], "~", y_idx)
    return ty


KW, KH, KTOP = 7.0, 5.75, 5.15


def kruschke_fig5():
    """Supplementary Fig. 3: model of lifetime reproductive success (Fig. 5b-g)."""
    k = Kruschke(KW, KH)
    _nb_core(k, KTOP, r"$\beta_0$", r"$\beta_g$", r"$\alpha$", r"$\log\mu_i = \beta_0 + \beta_{g(i)}$",
             r"$y_i$", None, r"$g = 2, \ldots, G$", None, r"$i$")
    k.defs([r"$y_i$: lifetime reproductive success of mother $i$", r"$g(i)$: generation of mother $i$",
            r"$\beta_{\mathrm{P0}} = 0$ (reference)", r"$\mathrm{RR}_g = e^{\beta_g}$  ($g$ / P0)",
            r"$m_g = e^{\beta_0 + \beta_g}$", r"$m_I = \mathrm{mean}_{g \in I}\, m_g$ (induction)",
            r"$m_V = \mathrm{mean}_{g \in V}\, m_g$ (reversal)", r"period ratio $= m_V / m_I$"], ncol=2)
    return k.fig


def kruschke_fig6_daily():
    """Supplementary Fig. 4: model of daily brood size (Fig. 6b,e,h)."""
    k = Kruschke(KW, KH)
    _nb_core(k, KTOP, r"$\beta_{0,rd}$", r"$\beta_{1,d}$", r"$\alpha_d$",
             r"$\log\mu_{id} = \beta_{0,r(i)d} + \beta_{1,d}\,x_i$", r"$y_{id}$",
             r"$r,d$", r"$d$", r"$d$", r"$i \mid d$")
    k.defs([r"$y_{id}$: brood of mother $i$ on day $d$", r"$x_i = 1$ if mother $i$ is $\it{Eu}$",
            r"$r(i) \in \{1, 2\}$: replicate of $i$", r"$d$: Day 1–4 (F5R3: 1, 2, 3+4)",
            r"$\mathrm{RR}_d = e^{\beta_{1,d}}$ ($\it{Eu}/\it{St}$)", r"$\it{St}$ mean $e^{\beta_{0,rd}}$",
            r"$\it{Eu}$ mean $e^{\beta_{0,rd}+\beta_{1,d}}$",
            r"$\mathrm{BF}_{01}$: Savage–Dickey at $\beta_{1,d} = 0$"], ncol=2)
    return k.fig


def kruschke_fig6_lifetime():
    """Supplementary Fig. 5: model of lifetime brood size (Fig. 6c,f,i)."""
    k = Kruschke(KW, KH)
    _nb_core(k, KTOP, r"$\beta_{0,r}$", r"$\beta_1$", r"$\alpha$",
             r"$\log\mu_i = \beta_{0,r(i)} + \beta_1\,x_i$", r"$y_i$", r"$r$", None, None, r"$i$")
    k.defs([r"$y_i = \sum_d y_{id}$: lifetime brood of mother $i$", r"$x_i = 1$ if mother $i$ is $\it{Eu}$",
            r"$r(i) \in \{1, 2\}$: replicate of $i$", r"$\mathrm{RR} = e^{\beta_1}$ ($\it{Eu}/\it{St}$)",
            r"$\it{St}$ mean $e^{\beta_{0,r}}$", r"$\it{Eu}$ mean $e^{\beta_{0,r}+\beta_1}$",
            r"$\mathrm{BF}_{01}$: Savage–Dickey at $\beta_1 = 0$"], ncol=2)
    return k.fig


# ============================================================================= trace plots
def coord_label(dim, value):
    value = str(value)
    if dim == "effect":
        return fmt_gen(value)
    if dim == "rep":
        return value.split(" (")[0]
    if dim == "day":
        return None if value == "LRS" else day_label(value)
    return value


def flat_coords(da):
    """[(label or None, (chain, draw) array)] for one posterior variable."""
    dims = [d for d in da.dims if d not in ("chain", "draw")]
    if not dims:
        return [(None, da.values)]
    stacked = da.stack(_c=dims).transpose("_c", "chain", "draw")
    out = []
    for i in range(stacked.sizes["_c"]):
        idx = stacked["_c"].values[i]
        idx = idx if isinstance(idx, tuple) else (idx,)
        parts = [p for p in (coord_label(d, v) for d, v in zip(dims, idx)) if p]
        out.append((", ".join(parts) or None, stacked.values[i]))
    return out


def trace_plot(trace, sym):
    """One row per variable: posterior density per chain (left), trace per chain (right).
    Colour = coordinate (Okabe-Ito, legend on the right), line style = chain."""
    post = trace.posterior
    names = list(post.data_vars)
    n = len(names)
    fig, axes = plt.subplots(n, 2, figsize=(183 * MM, (14 + 19 * n) * MM),
                             gridspec_kw=dict(width_ratios=[1, 2.1], wspace=0.12, hspace=0.55))
    fig.subplots_adjust(left=0.03, right=0.85, top=1 - 9 / (14 + 19 * n), bottom=7 / (14 + 19 * n))
    axes = np.atleast_2d(axes)
    for row, name in enumerate(names):
        axd, axt = axes[row]
        items = flat_coords(post[name])
        for ci, (lab, arr) in enumerate(items):
            col = OKABE_ITO[ci % len(OKABE_ITO)]
            for ch in range(arr.shape[0]):
                grid, dens = az.kde(arr[ch])
                axd.plot(grid, dens, color=col, lw=0.6, ls=CHAIN_LS[ch % 4])
                axt.plot(np.arange(arr.shape[1]), arr[ch], color=col, lw=0.25, alpha=0.55, ls="-", rasterized=True)
        axd.set_yticks([])
        axd.spines["left"].set_visible(False)
        axd.set_title(f"{name}   {sym.get(name, '')}", loc="left", fontsize=6.5, pad=2)
        axt.set_xlim(0, post.sizes["draw"])
        if any(lab for lab, _ in items):
            handles = [Line2D([], [], color=OKABE_ITO[i % len(OKABE_ITO)], lw=1.2, label=lab)
                       for i, (lab, _) in enumerate(items)]
            axt.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=5,
                       handlelength=1.2, ncol=1, labelspacing=0.15)
        if row < n - 1:
            axt.tick_params(labelbottom=False)
    axes[-1, 0].set_xlabel("Parameter value")
    axes[-1, 1].set_xlabel("Draw (per chain)")
    chains = [Line2D([], [], color="0.25", lw=0.7, ls=CHAIN_LS[c], label=f"Chain {c + 1}")
              for c in range(post.sizes["chain"])]
    fig.legend(handles=chains, loc="upper left", bbox_to_anchor=(0.03, 1 - 1.0 / (14 + 19 * n)),
               ncol=len(chains), fontsize=6, handlelength=2.4, columnspacing=1.5)
    return fig


# ============================================================================= summary tables
def summary(trace, sym):
    s = az.summary(trace, hdi_prob=0.95, round_to="none")
    params, syms = [], []
    post = trace.posterior
    for name in post.data_vars:
        for lab, _ in flat_coords(post[name]):
            params.append(name if lab is None else f"{name} [{lab}]")
            syms.append(sym.get(name, ""))
    assert len(params) == len(s)
    s.insert(0, "symbol", syms)
    s.insert(0, "parameter", params)
    s.index.name = "arviz_name"
    return s


def _num(v):
    a = abs(v)
    s = f"{v:.1f}" if a >= 100 else f"{v:.2f}" if a >= 10 else f"{v:.3f}"
    return s.replace("-", "−")


def summary_note(trace, label):
    n_ch, n_dr = trace.posterior.sizes["chain"], trace.posterior.sizes["draw"]
    div = int(trace.sample_stats["diverging"].sum())
    return (f"{label}.  NUTS, {n_ch} chains x {n_dr:,} draws after 2,000 tuning steps; {div} divergent "
            f"transitions.  HDI, highest density interval; MCSE, Monte Carlo standard error of the mean; "
            f"ESS, effective sample size.")


def summary_table(s, note):
    """Nature-style table: rules above/below the header and at the bottom, no vertical lines."""
    cols = [("Parameter", "parameter", 33), ("Symbol", "symbol", 15), ("Mean", "mean", 14), ("s.d.", "sd", 12),
            ("95% HDI", None, 26), ("MCSE", "mcse_mean", 12), ("ESS bulk", "ess_bulk", 14),
            ("ESS tail", "ess_tail", 14), (r"$\hat{R}$", "r_hat", 10)]
    width = sum(c[2] for c in cols) + 4
    rh = 3.4
    height = rh * (len(s) + 1) + 12
    fig = plt.figure(figsize=(width * MM, height * MM))
    X = lambda mm: mm / width
    Y = lambda mm: 1 - mm / height
    y_top = 2.0
    fig.add_artist(Line2D([X(2), X(width - 2)], [Y(y_top)] * 2, color="black", lw=0.6))
    x = 2
    for head, key, w in cols:
        ha = "left" if key in ("parameter", "symbol") else "right"
        fig.text(X(x if ha == "left" else x + w - 1), Y(y_top + rh / 2 + 0.2), head, ha=ha, va="center",
                 fontsize=6, fontweight="bold")
        x += w
    fig.add_artist(Line2D([X(2), X(width - 2)], [Y(y_top + rh)] * 2, color="black", lw=0.4))
    y = Y(y_top)
    for i, (_, r) in enumerate(s.iterrows()):
        y = Y(y_top + rh * (i + 1.5) + 0.2)
        x = 2
        for head, key, w in cols:
            if key is None:
                txt, ha = f"[{_num(r['hdi_2.5%'])}, {_num(r['hdi_97.5%'])}]", "right"
            elif key in ("parameter", "symbol"):
                txt, ha = str(r[key]), "left"
            elif key.startswith("ess"):
                txt, ha = f"{r[key]:,.0f}", "right"
            elif key == "r_hat":
                txt, ha = f"{r[key]:.3f}", "right"
            elif key == "mcse_mean":
                txt, ha = f"{r[key]:.1e}" if r[key] < 1e-3 else f"{r[key]:.4f}", "right"
            else:
                txt, ha = _num(r[key]), "right"
            fig.text(X(x if ha == "left" else x + w - 1), y, txt, ha=ha, va="center", fontsize=6)
            x += w
    y_bot = y_top + rh * (len(s) + 1) + 0.6
    fig.add_artist(Line2D([X(2), X(width - 2)], [Y(y_bot)] * 2, color="black", lw=0.6))
    for j, line in enumerate(textwrap.wrap(note, int(width * 0.62))):
        fig.text(X(2), Y(y_bot + 2.4 + 2.6 * j), line, ha="left", va="center", fontsize=5.5, color="#444444")
    return fig
