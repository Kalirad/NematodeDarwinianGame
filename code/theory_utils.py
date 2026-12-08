"""
theory_utils.py -- helpers for the figures of the eco-evolutionary model (main Figs. 2-4).

The model itself is in nematode_game.py (ODEs, parameters, simulation) and the invasion / isolate
competition analysis in isolate_competition.py. This module adds:

  community_params        the 21-isolate community of Figs. 2-3 (u_i spread evenly over [-6, 6])
  split_state             unpack a solution into resource, juveniles, predatory and non-predatory adults, u
  fitness_components      per-capita growth rate of each isolate and its parts (births, deaths, predation)
  max_fitness_scan        Fig. 2h: maximum per-capita growth rate of every isolate vs the trade-off kappa
  tau_scan                Fig. 4d: two isolates with different relaxation times tau_down after induction
  random_env_*            random switching environments (Fig. 3e-g), Lempel-Ziv complexity, block entropy
  draw_env_inset          the environment inset of Fig. 3e,f

All results are deterministic; the random environments are generated from fixed seeds.
"""
from __future__ import annotations

import math
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Callable

import numpy as np
import pandas as pd

from nematode_game import default_params, make_env_schedule, simulate, p_predator

U_MAX, N_ISOLATES = 6.0, 21
ENV_COLORS = {0: "#8fa9c4", 1: "#f0b44c"}      # E0 (non-inducing) slate blue, E1 (inducing) amber
ENV_NAMES = {0: r"$E_0$", 1: r"$E_1$"}
KAPPA_COLS = ["#ff9999", "#ff0000", "#800000"]  # kappa = 0.01 / 0.1 / 0.2 (Fig. 3g) or 0.1 / 0.2 / 0.4 (Fig. 2c)

STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.direction": "out", "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}


def _n_jobs(n_jobs=None):
    return n_jobs or max(1, (os.cpu_count() or 2) - 1)


def pmap(fn, tasks, n_jobs=None):
    """Parallel map over processes (fn must be importable, i.e. defined in a module)."""
    tasks = list(tasks)
    if _n_jobs(n_jobs) == 1 or len(tasks) < 2:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=_n_jobs(n_jobs)) as ex:
        return list(ex.map(fn, tasks, chunksize=1))


# ============================================================================ community
def community_params(kappa, n=N_ISOLATES, tau_down=30.0):
    """n isolates with induced strategies u1 spread evenly over [-6, 6]; non-inducing target u0 = -0.5 for all;
    tau_up = 1, tau_down = 30 (the settings of Figs. 2e-h and 3d-g)."""
    p0 = default_params(n=n, seed=1)
    return replace(p0, u1=np.linspace(-U_MAX, U_MAX, n), tau_down=np.full(n, float(tau_down)), kappa=kappa)


def split_state(sol, n):
    """(t, resource y, juveniles J, predatory adults P, non-predatory adults N, strategies u)."""
    Y = sol.y
    return sol.t, Y[0], Y[1:1 + n], Y[1 + n:1 + 2 * n], Y[1 + 2 * n:1 + 3 * n], Y[1 + 3 * n:1 + 4 * n]


def winner(sol, n):
    """Index of the isolate with most adults at the end of the run."""
    _, _, J, P, N, _ = split_state(sol, n)
    return int(np.argmax((P + N)[:, -1]))


# ============================================================================ per-capita growth rates
def fitness_components(sol, p):
    """Per-capita growth rate (fitness) of each isolate at each time point, and its parts:
    births, natural deaths and predation losses, all divided by the isolate's total density."""
    n = p.n
    n_steps = len(sol.t)
    fitness_total = np.zeros((n, n_steps))
    rate_birth = np.zeros((n, n_steps))
    rate_death_nat = np.zeros((n, n_steps))
    rate_death_pred = np.zeros((n, n_steps))
    R_traj = np.maximum(sol.y[0], 0)
    J_traj = np.maximum(sol.y[1:1 + n], 0)
    P_traj = np.maximum(sol.y[1 + n:1 + 2 * n], 0)
    N_traj = np.maximum(sol.y[1 + 2 * n:1 + 3 * n], 0)
    u_traj = sol.y[1 + 3 * n:]
    for t_idx in range(n_steps):
        R, J, P, N, u = R_traj[t_idx], J_traj[:, t_idx], P_traj[:, t_idx], N_traj[:, t_idx], u_traj[:, t_idx]
        total_bio = J + P + N
        mask = total_bio > 1e-6
        f_R = R / (p.H + R)
        dev_prob = np.array([p_predator(ui, p.s, p.theta) for ui in u])
        b_val = p.b0 * (1.0 - p.kappa * dev_prob)
        total_births = b_val * f_R * (P + N)
        total_natural_deaths = (p.dJ * J) + (p.dA * P) + (p.dA * N)
        denoms = 1.0 + np.sum(np.array([p.h[k, :] * p.alpha[k, :] * J for k in range(n)]), axis=1)
        total_predation_loss = np.zeros(n)
        for i in range(n):                         # victim i
            total_predation_loss[i] = sum(p.alpha[k, i] * P[k] * J[i] / denoms[k] for k in range(n))
        net_growth = total_births - total_natural_deaths - total_predation_loss
        fitness_total[mask, t_idx] = net_growth[mask] / total_bio[mask]
        rate_birth[mask, t_idx] = total_births[mask] / total_bio[mask]
        rate_death_nat[mask, t_idx] = -total_natural_deaths[mask] / total_bio[mask]
        rate_death_pred[mask, t_idx] = -total_predation_loss[mask] / total_bio[mask]
    return sol.t, fitness_total, rate_birth, rate_death_nat, rate_death_pred


def _max_fitness_task(kappa):
    p = community_params(kappa)
    sol = simulate(p, lambda t: 1, t_span=(0, 2000), n_points=2000, method="BDF")
    return fitness_components(sol, p)[1].max(axis=1)


def max_fitness_scan(kappas=np.linspace(0.0, 0.6, 100), n_jobs=None):
    """Fig. 2h: maximum per-capita growth rate of each of the 21 isolates over a run of T = 2000 in the
    inducing environment, for each kappa. Returns a DataFrame (rows: kappa, columns: isolate strategy u)."""
    rows = pmap(_max_fitness_task, list(kappas), n_jobs)
    return pd.DataFrame(np.array(rows), index=pd.Index(np.asarray(kappas), name="kappa"),
                        columns=[f"{u:g}" for u in np.linspace(-U_MAX, U_MAX, N_ISOLATES)])


# ============================================================================ Fig. 4: transgenerational relaxation
def two_isolate_tau(kappa, tau_a=50.0, tau_b=40.0, handling_time=0.1, T=200.0, n_points=200):
    """Two isolates induced to u = 6 that relax towards u0 = -0.5 in the non-inducing environment with
    relaxation times tau_a (isolate a) and tau_b (isolate b) (Fig. 4b,c)."""
    p0 = default_params(n=2, handling_time=handling_time)
    p = replace(p0, u0=np.array([-0.5, -0.5]), u1=np.array([6.0, 6.0]), kappa=kappa,
                tau_down=np.array([tau_a, tau_b]))
    y0 = np.array([10., 2., 2., 0., 0., 0., 0., p.u1[0], p.u1[1]])
    return p, simulate(p, lambda t: 0, y0, t_span=(0, T), n_points=n_points, method="BDF")


def _tau_task(args):
    kappa, tau_b = args
    p, sol = two_isolate_tau(kappa, tau_a=50.0, tau_b=tau_b)
    fit = fitness_components(sol, p)[1]
    _, _, J, P, N, _ = split_state(sol, 2)
    A = P + N
    b_biomass, total_biomass = A[1, -1] + J[1, -1], A[:, -1].sum() + J[:, -1].sum()
    return dict(kappa=kappa, tau_down_b=tau_b, mean_fitness_b=np.mean(fit[1]),
                mean_relative_fitness=np.mean(fit[1]) / np.mean(fit[0]), max_fitness_b=np.max(fit[1]),
                max_relative_fitness=np.max(fit[1]) / np.max(fit[0]), relative_biomass_b=b_biomass / total_biomass)


def tau_scan(kappas=(0.1, 0.2, 0.3, 0.35), taus=np.linspace(10, 100, 50), n_jobs=None):
    """Fig. 4d: isolate a has tau_down = 50; isolate b's tau_down is varied. max(w_b)/max(w_a) is the ratio of
    the maximum per-capita growth rates over the run."""
    return pd.DataFrame(pmap(_tau_task, [(k, t) for k in kappas for t in taus], n_jobs))


# ============================================================================ random environments
ENV_DEFAULTS = dict(n_segments=20, T_total=1000, min_duration=50, p_env1=0.5, start_env=1)


def random_env_segments(n_segments, T_total, min_duration, p_env1=0.5, start_env=None, rng=None):
    """Exactly n_segments segments over [0, T_total], each >= min_duration.
    Returns (segment start times, environment of each segment)."""
    if rng is None:
        rng = np.random.default_rng()
    if n_segments * min_duration > T_total:
        raise ValueError("T_total too small for n_segments * min_duration.")
    remaining = T_total - n_segments * min_duration
    weights = rng.dirichlet(np.ones(n_segments))
    durations = min_duration + remaining * weights
    switch_times = np.concatenate(([0.0], np.cumsum(durations)[:-1]))
    env_values = rng.binomial(1, p_env1, size=n_segments).astype(int)
    if start_env is not None:
        env_values[0] = int(start_env)
    return switch_times, env_values


def random_env_schedule_fixed_total(n_segments, T_total, min_duration, p_env1=0.5, start_env=None, rng=None):
    """env(t) for a random environment (same random draws as random_env_segments)."""
    return make_env_schedule(*random_env_segments(n_segments, T_total, min_duration, p_env1, start_env, rng))


def env_from_seed(seed, **overrides):
    """(env(t), switch times, values) for a seed; each seed is an independent random stream (Fig. 3e,f)."""
    st, ev = random_env_segments(**{**ENV_DEFAULTS, **overrides}, rng=np.random.default_rng(seed))
    return make_env_schedule(st, ev), st, ev


def lempel_ziv_complexity(v) -> int:
    """Lempel-Ziv (LZ76) complexity of a binary sequence."""
    s = "".join(map(str, v))
    n = len(s)
    if n == 0:
        return 0
    complexity, k, l = 1, 1, 1
    while True:
        if k + l > n:
            break
        if s[k:k + l] in s[0:k + l - 1]:
            l += 1
        else:
            complexity += 1
            k += l
            l = 1
    return complexity


def shannon_block_entropy(v, k: int = 2) -> float:
    """Shannon entropy (bits) of overlapping blocks of length k."""
    if len(v) < k:
        return 0.0
    blocks = [tuple(v[i:i + k]) for i in range(len(v) - k + 1)]
    counts = Counter(blocks)
    total = len(blocks)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def _segments(st, ev, t0, t1):
    ends = np.append(st[1:], np.inf)
    for s, e, v in zip(st, ends, ev):
        s, e = max(s, t0), min(e, t1)
        if e > s:
            yield s, e, int(v)


def draw_env_inset(ax, st, ev, t0, t1, title="Environment", show_time=False):
    """Two-level step wave on coloured bands (amber = E1, blue = E0)."""
    xs, ys = [], []
    for s, e, v in _segments(st, ev, t0, t1):
        ax.axvspan(s, e, color=ENV_COLORS[v], alpha=0.35, lw=0)
        xs += [s, e]
        ys += [v, v]
    ax.plot(xs, ys, color="0.15", lw=2, solid_joinstyle="miter")
    ax.set_xlim(t0, t1)
    ax.set_ylim(-0.25, 1.25)
    ax.set_facecolor("white")
    ax.set_yticks([0, 1], [ENV_NAMES[0], ENV_NAMES[1]], fontsize=11)
    ax.tick_params(axis="y", length=0, pad=3)
    if show_time:
        ax.tick_params(axis="x", labelsize=9, length=3)
    else:
        ax.set_xticks([])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("0.4")
    title_artist = ax.set_title(title, fontsize=12, pad=4, loc="left")
    backing = dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9)
    for lbl in ax.get_yticklabels():
        lbl.set_bbox(backing)
    title_artist.set_bbox(backing)


def env_barcode(ax, st, ev, T, label):
    """One environment pattern as a colour strip (amber = E1, blue = E0)."""
    for s, e, v in _segments(st, ev, 0, T):
        ax.axvspan(s, e, color=ENV_COLORS[v], lw=0)
    ax.set_xlim(0, T)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(label, fontsize=9, loc="left", pad=2)
    for sp in ax.spines.values():
        sp.set_visible(False)


# ============================================================================ Fig. 3e,f
T_END = 800


def run_env_sim(env, k=0.1, n=N_ISOLATES, t_end=T_END):
    """21-isolate community in a switching environment env(t)."""
    p = community_params(k, n)
    return p, simulate(p, env, t_span=(0, t_end), n_points=t_end, method="BDF")


def draw_community(p, sol, st, ev, k, title=None, inset_anchor=(0.12, 0.62)):
    """Fig. 3e,f: community dynamics with the environment inset (left) and the winner on p(u) (right)."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    from nematode_game import logistic

    t, Y, n = sol.t, sol.y, p.n
    y = Y[0]
    J = Y[1:1 + n]
    A = Y[1 + n:1 + 2 * n] + Y[1 + 2 * n:1 + 3 * n]
    winner_idx = np.argmax(A[:, -1])
    with sns.plotting_context("talk", font_scale=1.1):
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        adults = sns.color_palette("rocket_r", n_colors=n)
        ax = axes[0]
        ax.plot(t, y, lw=3, ls="--", color="gray")
        for i in range(n):
            ax.plot(t, A[i] + J[i], lw=5, color=adults[i])
        ax.set_xlim(t[0], t[-1])
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.set_xlabel("Time")
        ax.set_ylabel("Abundance")
        ax.set_title(title or rf"Community dynamics ($\kappa = {k}$)", pad=10)
        ax = axes[1]
        u_range = np.linspace(-6, 6, 100)
        ax.plot(u_range, [logistic(p.s * u) for u in u_range], lw=4)
        ax.errorbar(x=p.u1, y=[logistic(p.s * u) for u in p.u1],
                    fmt="o", color="gray", ecolor="gray", elinewidth=2, capsize=5)
        ax.scatter(x=p.u1[winner_idx], y=logistic(p.s * p.u1[winner_idx]),
                   color=adults[winner_idx], s=300, zorder=5)
        ax.set_ylabel(r"$p_{i}$")
        ax.set_xlabel(r"Strategy $u_i$")
        sns.despine(fig=fig, top=True, right=True)
        fig.tight_layout()
        axins = inset_axes(axes[0], width="42%", height="22%", bbox_to_anchor=(*inset_anchor, 1, 1),
                           bbox_transform=axes[0].transAxes, loc="lower left", borderpad=0)
        draw_env_inset(axins, st, ev, t[0], t[-1])
        for sp in axins.spines.values():
            sp.set_visible(True); sp.set_color("0.3"); sp.set_linewidth(1.2)
    return fig
