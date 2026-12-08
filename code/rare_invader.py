"""rare_invader.py -- closed-form invasion fitness of a rare invading isolate (Supplementary Note 1,
Supplementary Fig. 1). Kin recognition: eta_ii = 0.

Notation as in the manuscript: eta = attack rate between isolates, gamma = maturation rate,
alpha(M) = spectral abscissa of the invader's Jacobian M = invasion fitness, fbar = f(y*).

validate() checks the closed form against the numerical spectral abscissa of
isolate_competition.invasion_fitness; numbers() prints the values quoted in Supplementary Note 1;
fig_phase() draws Supplementary Fig. 1. Run as a script to do all three (figures go to ../figures/).
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from nematode_game import Params                      # noqa: E402
from isolate_competition import (ALPHA as ETA,        # noqa: E402  (attack rate eta = 0.8)
                                 resident_equilibrium, invasion_fitness)

P = Params(n=1)
GAMMA, DJ, DA, B0 = P.m, P.dJ, P.dA, P.b0
RHO, K, H, CJ, CA, SIGMA = P.rho, P.K_R, P.H, P.cJ, P.cA, P.s


def p_of(u):
    return 1.0 / (1.0 + np.exp(-SIGMA * np.asarray(u, dtype=float)))


def resident(u_res, kappa):
    """Resident equilibrium in closed form (Eqs. fbar, resdens). Returns a dict of arrays."""
    pr = p_of(u_res)
    br = B0 * (1 - kappa * pr)
    fb = (GAMMA * DA + np.sqrt((GAMMA * DA) ** 2 + 4 * GAMMA * DA * DJ * br)) / (2 * GAMMA * br)
    with np.errstate(divide="ignore", invalid="ignore"):
        ys = H * fb / (1 - fb)
        xJ = RHO * (K - ys) / (fb * (CJ + CA * GAMMA * fb / DA))
    xA = GAMMA * fb * xJ / DA
    persists = (fb < 1) & (ys < K)
    return dict(pr=pr, br=br, fb=fb, ys=ys, xJ=xJ, xA=xA, xP=pr * xA, persists=persists)


def invader(u_inv, u_res, kappa, eta=ETA):
    """alpha(M), R_inv and its two factors for a rare isolate u_inv against resident u_res.
    eta = 0 gives a variant within the resident isolate (kin-recognised)."""
    r = resident(u_res, kappa)
    bi = B0 * (1 - kappa * p_of(u_inv))
    phi = eta * r["xP"]                                   # per-capita predation rate, Eq. hazard
    a = GAMMA * r["fb"] + DJ + phi
    w = 0.5 * (-(a + DA) + np.sqrt((a - DA) ** 2 + 4 * bi * GAMMA * r["fb"] ** 2))
    fec = bi / r["br"]
    pred = 1.0 / (1.0 + phi / (GAMMA * r["fb"] + DJ))
    Q = eta * r["xA"] / (GAMMA * r["fb"] + DJ)
    return dict(w=w, R=fec * pred, fec=fec, pred=pred, phi=phi, Q=Q, **r)


# ---------------------------------------------------------------- checks against the numerical code
def validate():
    err_new = err_var = 0.0
    pts = {}
    for k in [0.0, 0.05, 0.2, 0.4]:
        for ur in [-6.0, -3.0, 0.0, 3.0, 6.0]:
            ys, p = resident_equilibrium(ur, k)
            for ui in [-6.0, -3.0, 0.0, 3.0, 6.0]:
                wn = invasion_fitness(ui, ys, p, lineage="new")
                wv = invasion_fitness(ui, ys, p, lineage=0)
                err_new = max(err_new, abs(wn - invader(ui, ur, k)["w"]))
                err_var = max(err_var, abs(wv - invader(ui, ur, k, eta=0.0)["w"]))
                pts[(k, ur, ui)] = wn
    return err_new, err_var, pts


def numbers():
    print("best grid invader u_inv = -6:")
    for k in [0.0, 0.05, 0.2, 0.4]:
        for ur in [-6.0, 0.0, 6.0]:
            d = invader(-6.0, ur, k)
            print(f"  kappa={k:<4} u_res={ur:+.0f}: alpha(M)={d['w']:+.4f}  R={d['R']:.3f}  "
                  f"fec={d['fec']:.3f}  pred={d['pred']:.3f}  Q={d['Q']:.2f}  y*={d['ys']:.3f}")
    us = np.linspace(-6, 6, 1201)
    for kmax in [0.4, 0.6]:
        ks = np.linspace(0, kmax, 81)
        Q = np.array([invader(-50.0, us, k)["Q"] for k in ks])
        print(f"  Q over u_res in [-6,6], kappa <= {kmax}: [{Q.min():.2f}, {Q.max():.2f}]")
    # smallest kappa at which some persisting resident can be invaded by p_inv -> 0
    def invadable(k):
        d = invader(-50.0, us, k)
        return np.any(d["persists"] & (d["R"] > 1))
    lo, hi = 0.6, 0.8
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if invadable(mid) else (mid, hi)
    lo2, hi2 = 0.6, 0.8                                  # resident u_res = 6 persists up to
    for _ in range(40):
        mid = 0.5 * (lo2 + hi2)
        lo2, hi2 = (mid, hi2) if resident(6.0, mid)["persists"] else (lo2, mid)
    d = invader(-50.0, 6.0, hi)
    print(f"  rare invasion first possible at kappa = {hi:.4f} (u_res = 6, y* = {d['ys']:.2f}); "
          f"resident u_res = 6 persists up to kappa = {lo2:.4f}")
    for k in [0.72, 0.73, 0.76, 0.8]:                    # the invadable strip along the extinction boundary
        d = invader(-50.0, us, k)
        inv, per = us[d["persists"] & (d["R"] > 1)], us[d["persists"]]
        print(f"  kappa={k}: invadable u_res in [{inv.min():.2f}, {inv.max():.2f}], "
              f"resident persists for u_res <= {per.max():.2f}")


# ---------------------------------------------------------------- figures
# Nature style for all figures
MM = 1 / 25.4
NATURE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"], "font.size": 7,
    "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.cal": "cmsy10",
    "axes.linewidth": 0.5, "axes.edgecolor": "black", "axes.labelcolor": "black", "text.color": "black",
    "xtick.color": "black", "ytick.color": "black", "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "lines.linewidth": 0.75, "hatch.linewidth": 0.3, "legend.frameon": False, "legend.handlelength": 1.6,
    "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3, "axes.unicode_minus": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
}


def use_style():
    plt.rcParams.update(NATURE)


BLUE, VERM, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#808080"    # Okabe-Ito
RDBU = LinearSegmentedColormap.from_list("RdBu", ["#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0",
                                                  "#f7f7f7", "#fddbc7", "#f4a582", "#d6604d", "#b2182b",
                                                  "#67001f"])


def panel_label(ax, s, x=-0.2):
    ax.text(x, 1.0, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def fig_fitness(pts):
    fig, axs = plt.subplots(1, 2, figsize=(120 * MM, 48 * MM))
    fig.subplots_adjust(left=0.1, right=0.985, bottom=0.2, top=0.92, wspace=0.42)
    u = np.linspace(-6, 6, 241)
    k = 0.2
    ax = axs[0]
    for ur, c in zip([-6.0, 0.0, 6.0], [BLUE, VERM, GREEN]):
        ax.plot(u, invader(u, ur, k)["w"], color=c, label=fr"$u_{{\mathrm{{res}}}}={ur:.0f}$".replace("-", "−"))
        ui = np.array([-6.0, -3.0, 0.0, 3.0, 6.0])
        ax.plot(ui, [pts[(k, ur, v)] for v in ui], "o", ms=2.6, mfc=c, mec="white", mew=0.4, color=c)
    ax.axhline(0, color=GREY, lw=0.5, ls=(0, (3, 2)))
    ax.set_xlabel(r"Invader strategy, $u_{\mathrm{inv}}$")
    ax.set_ylabel(r"Invasion fitness, $\alpha(\mathbf{M})$")
    ax.set_xticks([-6, -3, 0, 3, 6])
    ax.legend(loc="center right", title=r"$\kappa=0.2$", title_fontsize=6)
    panel_label(ax, "a")

    ax = axs[1]
    for kk, c in zip([0.0, 0.2, 0.4], [BLUE, VERM, GREEN]):
        ax.plot(u, invader(-6.0, u, kk)["w"], color=c, label=fr"$\kappa={kk:g}$")
    ax.axhline(0, color=GREY, lw=0.5, ls=(0, (3, 2)))
    ax.set_xlabel(r"Resident strategy, $u_{\mathrm{res}}$")
    ax.set_ylabel(r"$\alpha(\mathbf{M})$, best rare invader")
    ax.set_xticks([-6, -3, 0, 3, 6])
    ax.set_ylim(-0.21, 0.02)
    ax.legend(loc="center right")
    panel_label(ax, "b")
    return fig


def fig_factors():
    fig, ax = plt.subplots(figsize=(89 * MM, 58 * MM))
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.17, top=0.96)
    u = np.linspace(-6, 6, 241)
    k = 0.4
    d = invader(-6.0, u, k)
    ax.plot(u, d["fec"], color=BLUE)
    ax.plot(u, d["pred"], color=VERM)
    ax.plot(u, d["R"], color="black", lw=1.0)
    ax.axhline(1, color=GREY, lw=0.5, ls=(0, (3, 2)))
    ax.set_yscale("log")
    ax.set_ylim(0.03, 3)
    ax.set_yticks([0.03, 0.1, 0.3, 1, 3])
    ax.set_yticklabels(["0.03", "0.1", "0.3", "1", "3"])
    ax.set_xticks([-6, -3, 0, 3, 6])
    ax.set_xlabel(r"Resident strategy, $u_{\mathrm{res}}$")
    ax.set_ylabel(r"Factor of $\mathcal{R}_{\mathrm{inv}}$")
    ax.text(4.2, d["fec"][-1] * 1.12, "Fecundity", color=BLUE, ha="center", va="bottom", fontsize=6)
    ax.text(4.2, d["pred"][int(0.85 * len(u))] * 1.2, "Predation", color=VERM, ha="center", va="bottom",
            fontsize=6)
    ax.text(1.4, 0.1, r"$\mathcal{R}_{\mathrm{inv}}$", ha="center", va="bottom", fontsize=7)
    return fig


def fig_phase():
    norm = TwoSlopeNorm(vmin=-1.5, vcenter=0.0, vmax=0.5)
    box = dict(k=(0.70, 0.80), u=(1.5, 6.0))
    fig = plt.figure(figsize=(183 * MM, 62 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 0.045], wspace=0.28,
                          left=0.075, right=0.925, bottom=0.17, top=0.93)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    cax = fig.add_subplot(gs[0, 2])
    grids = [((0.0, 0.8), (-6.0, 6.0), (401, 241)), (box["k"], box["u"], (501, 451))]
    for ax, (klim, ulim, n) in zip(axs, grids):
        KK, UU = np.meshgrid(np.linspace(*klim, n[0]), np.linspace(*ulim, n[1]))
        d = invader(-50.0, UU, KK)                   # p_inv -> 0: the best possible rare invader
        with np.errstate(divide="ignore", invalid="ignore"):
            logR = np.where(d["persists"], np.log10(d["R"]), np.nan)
        m = ax.pcolormesh(KK, UU, logR, cmap=RDBU, norm=norm, shading="auto", rasterized=True)
        ext = np.where(d["persists"], np.nan, 1.0)
        ax.contourf(KK, UU, ext, levels=[0.5, 1.5], colors=["#e0e0e0"])
        ax.contourf(KK, UU, ext, levels=[0.5, 1.5], colors="none", hatches=["//////"])
        ax.contour(KK, UU, np.where(d["persists"], d["R"], np.nan), levels=[1.0], colors="black",
                   linewidths=0.75)
        ax.set_xlim(*klim)
        ax.set_ylim(*ulim)
        ax.set_xlabel(r"Trade-off strength, $\kappa$")
        for sp in ("top", "right"):                  # heat maps keep a full frame
            ax.spines[sp].set_visible(True)
    axs[0].set_ylabel(r"Resident strategy, $u_{\mathrm{res}}$")
    axs[1].set_ylabel(r"Resident strategy, $u_{\mathrm{res}}$")
    axs[0].set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    axs[1].set_xticks([0.70, 0.725, 0.75, 0.775, 0.80])
    axs[1].set_xticklabels(["0.700", "0.725", "0.750", "0.775", "0.800"])
    axs[0].set_yticks([-6, -4, -2, 0, 2, 4, 6])
    axs[1].set_yticks([2, 3, 4, 5, 6])
    axs[0].add_patch(plt.Rectangle((box["k"][0], box["u"][0]), box["k"][1] - box["k"][0],
                                   box["u"][1] - box["u"][0], fill=False, ec="black", lw=0.5, ls=(0, (2, 1))))
    axs[0].text(box["k"][0] - 0.012, box["u"][0] + 0.15, "b", fontsize=6, fontweight="bold", ha="right",
                va="bottom")
    axs[0].text(0.3, 2.0, "No rare isolate can invade", ha="center", va="center", fontsize=6,
                color="white")
    axs[1].text(0.785, 4.9, "Resident\nextinct", ha="center", va="center", fontsize=6,
                bbox=dict(fc="#e0e0e0", ec="none", pad=1.2))
    axs[1].annotate(r"$\mathcal{R}_{\mathrm{inv}}>1$", xy=(0.755, 3.1), xytext=(0.712, 2.2), fontsize=6,
                    arrowprops=dict(arrowstyle="-", color="black", lw=0.5))
    cb = fig.colorbar(m, cax=cax)
    cb.set_label(r"$\log_{10}\,\mathcal{R}_{\mathrm{inv}}$ of the best rare invader", labelpad=3)
    cb.set_ticks([-1.5, -1.0, -0.5, 0.0, 0.5])
    cb.set_ticklabels(["−1.5", "−1.0", "−0.5", "0", "0.5"])
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(width=0.5, length=2)
    for ax, lab in zip(axs, "ab"):
        ax.text(-0.13 if lab == "a" else -0.16, 1.0, lab, transform=ax.transAxes, fontsize=8,
                fontweight="bold", va="bottom", ha="left")
    return fig


if __name__ == "__main__":
    use_style()
    out = os.path.join(os.path.dirname(HERE), "figures")
    os.makedirs(out, exist_ok=True)
    e1, e2, pts = validate()
    print(f"max |closed form - numerical|: new isolate {e1:.1e}, variant within isolate {e2:.1e}")
    numbers()
    fig_fitness(pts).savefig(os.path.join(out, "SI_rare_invader_fitness.pdf"))
    fig_factors().savefig(os.path.join(out, "SI_rare_invader_factors.pdf"))
    fig_phase().savefig(os.path.join(out, "SI_Fig1_rare_invader_phase.pdf"))
    print("figures written to", out)
