"""
Script Name: isolate_competition.py
Project:     Game-theoretic analysis of the evolution of mouth-form plasticity and its non-genetic inheritance in P. pacificus nematode
Author(s):   Ata Kalirad (ORCID: 0000-0002-9500-3903)
Created:     2026-11-30
Version:     1.0.0

Description:
    Invasion analysis and frequency-dependent competition between isolates with kin recognition
    (alpha_ii = 0), built on nematode_game.py. Used by notebooks/main_theory.ipynb (Figs. 2 and 3a-c);
    the derivation is in the Methods. Notation follows the Methods:

        M, G_i        G matrix of a rare invading isolate / of a member of isolate i
        alpha(M)      spectral abscissa = invasion fitness
        Phi_res       per-capita predation hazard on the focal lineage's juveniles
        f*(u_B|u_A)   minimum initial frequency at which isolate B displaces isolate A

    The functions that run many simulations take n_jobs and run in parallel. They live in this module
    (not in the notebook) so that worker processes can import them.

Requirements / Environment:
    See `environment.yml` for environment specification.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from scipy import linalg
from scipy.integrate import solve_ivp

from nematode_game import default_params, f_resource, fecundity, odes, p_predator, simulate

ALPHA, HT = 0.8, 0.1     # between-isolate attack rate alpha_ji and handling time h_ji (j != i), as in default_params


def _n_jobs(n_jobs):
    return n_jobs or max(1, (os.cpu_count() or 2) - 1)


def _pmap(fn, tasks, n_jobs=None):
    tasks = list(tasks)
    if _n_jobs(n_jobs) == 1 or len(tasks) < 2:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=_n_jobs(n_jobs)) as ex:
        return list(ex.map(fn, tasks, chunksize=1))


# --------------------------------------------------------------------------------------------- G function
def unpack_state(yv, n):
    """State layout of nematode_game.odes: [y, x_J(s), x_P(s), x_N(s), u(s)]."""
    yv = np.asarray(yv, dtype=float)
    y = max(yv[0], 0.0)
    J = np.maximum(yv[1:1 + n], 0.0)
    P = np.maximum(yv[1 + n:1 + 2 * n], 0.0)
    N = np.maximum(yv[1 + 2 * n:1 + 3 * n], 0.0)
    u = yv[1 + 3 * n:1 + 4 * n]
    return y, J, P, N, u


def predation_hazard(attack_on_focal, J, P, p):
    """Phi_res: per-capita hazard on a rare focal juvenile, sum_k alpha_k,focal x_Pk / (1 + sum_m h_km alpha_km x_Jm)."""
    denom = 1.0 + np.sum(p.h * p.alpha * J[None, :], axis=1)
    return float(np.sum(np.asarray(attack_on_focal) * P / denom))


def stage_matrix(u_focal, y, Phi_res, p):
    """G matrix of a rare focal lineage with strategy u_focal (M for an invading isolate)."""
    fy = f_resource(y, p.H)
    pu = p_predator(u_focal, p.s, p.theta)
    b = fecundity(p.b0, p.kappa, pu)
    return np.array([
        [-(p.m * fy) - p.dJ - Phi_res, b * fy, b * fy],
        [pu * p.m * fy, -p.dA, 0.0],
        [(1 - pu) * p.m * fy, 0.0, -p.dA],
    ])


def invasion_fitness(u_focal, yv, p, lineage="new"):
    """alpha(M) for a rare focal lineage in community state yv.

    lineage='new' -> a new isolate, attacked by every resident at rate ALPHA;
    lineage=i     -> a variant within resident isolate i (kin-recognised by isolate i's predators): alpha(G_i).
    """
    y, J, P, N, u = unpack_state(yv, p.n)
    attack = np.full(p.n, ALPHA) if lineage == "new" else p.alpha[:, lineage]
    Phi_res = predation_hazard(attack, J, P, p)
    return float(np.max(linalg.eigvals(stage_matrix(u_focal, y, Phi_res, p)).real))


# ----------------------------------------------------------------------------------- rare-invader analysis
def resident_equilibrium(u_res, kappa, T=2000.0, tol=1e-6):
    """Single resident isolate at its ecological equilibrium (y*, x*) (environment 0, u fixed at u_res)."""
    p = replace(default_params(n=1, alpha=ALPHA, handling_time=HT, seed=1), u0=np.array([u_res]), kappa=kappa)
    y0 = np.array([10.0, 5.0, 0.0, 0.0, u_res])
    ys = simulate(p, lambda t: 0, y0, t_span=(0, T), n_points=20).y[:, -1]
    resid = np.abs(odes(T, ys, p, lambda t: 0)[:4]).max()
    if resid > tol:
        raise RuntimeError(f"resident at u={u_res} not at equilibrium (|dx/dt|={resid:.1e})")
    return ys, p


def _invasion_column(args):
    u_res, u_vals, kappa, lineage = args
    ys, p = resident_equilibrium(u_res, kappa)
    return [invasion_fitness(v, ys, p, lineage=lineage) for v in u_vals]


def invasion_grid(u_vals, kappa, lineage="new", n_jobs=None):
    """H[j, i] = alpha(M) of focal strategy u_vals[j] against resident u_vals[i].

    lineage='new' -> invading isolate (isolate invasion plot); lineage=0 -> variant within the resident (PIP).
    """
    cols = _pmap(_invasion_column, [(u, u_vals, kappa, lineage) for u in u_vals], n_jobs)
    return np.array(cols).T


def simulated_invasion_rate(u_res, u_inv, kappa, t_fit=(10.0, 30.0), eps=1e-6):
    """Growth exponent of a new isolate introduced at x_J = eps into the resident at equilibrium (full ODE)."""
    ys, _ = resident_equilibrium(u_res, kappa)
    p2 = replace(default_params(n=2, alpha=ALPHA, handling_time=HT, seed=1), u0=np.array([u_res, u_inv]), kappa=kappa)
    y, J0, P0, N0, _ = ys
    y0 = np.array([y, J0, eps, P0, 0.0, N0, 0.0, u_res, u_inv])
    sol = solve_ivp(lambda t, x: odes(t, x, p2, lambda t: 0), (0, t_fit[1]), y0, method="LSODA",
                    t_eval=np.linspace(0, t_fit[1], 400), rtol=1e-10, atol=1e-16)
    tot = sol.y[2] + sol.y[4] + sol.y[6]
    m = sol.t >= t_fit[0]
    return float(np.polyfit(sol.t[m], np.log(tot[m]), 1)[0])


def _validation_task(args):
    u_res, u_inv, kappa = args
    ys, p = resident_equilibrium(u_res, kappa)
    return simulated_invasion_rate(u_res, u_inv, kappa), invasion_fitness(u_inv, ys, p, lineage="new")


def validate_invasion(cases, n_jobs=None):
    """[(u_res, u_inv, kappa), ...] -> array of (simulated rate, alpha(M))."""
    return np.array(_pmap(_validation_task, cases, n_jobs))


# ------------------------------------------------------------------------ frequency-dependent competition
DEFAULT_CONTEST = dict(J0=10.0, y0=10.0, T=1500.0, criterion="total", plastic=False)


def final_freq_B(uA, uB, fB, kappa, J0=10.0, y0=10.0, T=1500.0, criterion="total", plastic=False):
    """Frequency of isolate B at time T after mixing A and B as juveniles (B at initial frequency fB).

    plastic=False: environment 0, strategies fixed at uA, uB.
    plastic=True : environment 1 with the Fig. 2 settings: strategies start at the non-inducing target
                   u0 = -0.5 and relax to uA, uB (tau_up = 1, tau_down = 30).
    criterion: 'total' (J + P + N) or 'adults' (P + N).
    """
    base = default_params(n=2, alpha=ALPHA, handling_time=HT, seed=1)
    if plastic:
        p = replace(base, u1=np.array([uA, uB]), tau_down=np.full(2, 30.0), kappa=kappa)
        env, u_init = (lambda t: 1), p.u0.copy()
    else:
        p = replace(base, u0=np.array([uA, uB]), kappa=kappa)
        env, u_init = (lambda t: 0), np.array([uA, uB])
    x0 = np.array([y0, (1 - fB) * J0, fB * J0, 0.0, 0.0, 0.0, 0.0, *u_init])
    sol = solve_ivp(lambda t, x: odes(t, x, p, env), (0, T), x0, method="LSODA", rtol=1e-8, atol=1e-12)
    x = np.maximum(sol.y[:, -1], 0.0)
    J, P, N = x[1:3], x[3:5], x[5:7]
    A = P + N if criterion == "adults" else J + P + N
    return float(A[1] / A.sum())


def critical_frequency(uA, uB, kappa, lo=1e-4, hi=1 - 1e-4, iters=14, **contest):
    """f*(u_B|u_A): minimal initial frequency of B for B to displace A (bisection in logit space)."""
    if uA == uB:
        return 0.5
    if final_freq_B(uA, uB, lo, kappa, **contest) > 0.5:
        return lo
    if final_freq_B(uA, uB, hi, kappa, **contest) < 0.5:
        return hi
    a, b = np.log(lo / (1 - lo)), np.log(hi / (1 - hi))
    for _ in range(iters):
        mid = 0.5 * (a + b)
        if final_freq_B(uA, uB, 1 / (1 + np.exp(-mid)), kappa, **contest) > 0.5:
            b = mid
        else:
            a = mid
    return float(1 / (1 + np.exp(-0.5 * (a + b))))


def _fstar_task(args):
    uA, uB, kappa, contest = args
    return critical_frequency(uA, uB, kappa, **contest)


def fstar_grid(u_grid, kappa, n_jobs=None, **contest):
    """F[j, i] = f*(u_B = u_grid[j] | u_A = u_grid[i]); uses f*(u_A|u_B) = 1 - f*(u_B|u_A)."""
    c = {**DEFAULT_CONTEST, **contest}
    pairs = [(i, j) for i in range(len(u_grid)) for j in range(i + 1, len(u_grid))]
    vals = _pmap(_fstar_task, [(u_grid[i], u_grid[j], kappa, c) for i, j in pairs], n_jobs)
    F = np.full((len(u_grid), len(u_grid)), 0.5)
    for (i, j), f in zip(pairs, vals):
        F[j, i], F[i, j] = f, 1 - f
    return F


def fstar_sections(uA_list, uB_grid, kappa, n_jobs=None, **contest):
    """S[a, j] = f*(u_B = uB_grid[j] | u_A = uA_list[a])."""
    c = {**DEFAULT_CONTEST, **contest}
    tasks = [(uA, uB, kappa, c) for uA in uA_list for uB in uB_grid]
    return np.array(_pmap(_fstar_task, tasks, n_jobs)).reshape(len(uA_list), len(uB_grid))


# ---------------------------------------------------------------------------- community (Fig. 2 settings)
def _community_task(args):
    s, kappa, T = args
    p = replace(default_params(n=s, seed=1), u1=np.linspace(-6, 6, s), tau_down=np.full(s, 30.0), kappa=kappa)
    sol = simulate(p, lambda t: 1, t_span=(0, T), n_points=200, method="BDF")
    y, J, P, N, u = unpack_state(sol.y[:, -1], s)
    A = P + N
    return float(p.u1[np.argmax(A)]), A / A.sum()


def community_winner(s_list, kappa_list, T=2000.0, n_jobs=None):
    """Winner (strategy of the isolate with most adults at T) of a community of s isolates with u_i spread
    evenly over [-6, 6], environment 1, tau_down = 30 (the Fig. 2E-H setting). Returns W[k, a] and the
    adult frequencies freq[(s, kappa)]."""
    tasks = [(s, k, T) for k in kappa_list for s in s_list]
    out = _pmap(_community_task, tasks, n_jobs)
    W = np.array([o[0] for o in out]).reshape(len(kappa_list), len(s_list))
    freq = {(s, k): o[1] for (s, k, _), o in zip(tasks, out)}
    return W, freq
