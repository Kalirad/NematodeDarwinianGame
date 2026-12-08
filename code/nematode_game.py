"""
Script Name: nematode_game.py
Project:     Game-theoretic analysis of the evolution of mouth-form plasticity and its non-genetic inheritance in P. pacificus nematode 
Author(s):   Ata Kalirad (ORCID: 0000-0002-9500-3903)
Created:     2026-02-05
Updated:     2026-11-27
Version:     1.3.0

Description:
    Code used to simulate the dynamics of a multi-species nematode system with plasticity in
    mouth-form and non-genetic inheritance. see notebooks/main_theory.ipynb for examples of how to use the code.
    
Requirements / Environment:
    See `environment.yml` for environment specification.)
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, replace
from typing import Tuple, Callable, Optional

from scipy.integrate import solve_ivp


@dataclass
class Params:
    n: int = 10

    # Resource
    rho: float = 0.8
    K_R: float = 5.0
    H: float = 1.0

    # Common demography (shared across species)
    b0: float = 1.2
    m: float = 0.7
    dJ: float = 0.2
    dA: float = 0.2

    # Resource consumption coefficients (shared across species)
    cJ: float = 0.4
    cA: float = 0.3

    # Predator-development function p(u) = logistic(s*(u-theta)) (shared)
    s: float = 1
    theta: float = 0.0

    # Fecundity tradeoff b(u) = b0 * (1 - kappa * p(u)) (shared)
    kappa: float = 0.1

    # Predation: alpha[k,i] predator k attacks juvenile i (n x n)
    alpha: Optional[np.ndarray] = None
    # Handling times h[k,i] (n x n)
    h: Optional[np.ndarray] = None

    # Strategy targets per species in env 0 and env 1 (length n)
    u0: Optional[np.ndarray] = None
    u1: Optional[np.ndarray] = None

    # Strategy update mode per species (length n):
    # 0 = always instant; 1 = downshifts relax (and upshifts can be instant if you choose; here we keep symmetric relax)
    tei: Optional[np.ndarray] = None

    # Two relaxation times per species (length n)
    tau_up: Optional[np.ndarray] = None
    tau_down: Optional[np.ndarray] = None

def f_resource(y: float, H: float) -> float:
    y = max(float(y), 0.0)
    return y / (H + y)


def logistic(z: float) -> float:
    # Stable logistic for scalar
    z = float(z)
    if z >= 0:
        ez = np.exp(-z)
        return 1.0 / (1.0 + ez)
    else:
        ez = np.exp(z)
        return ez / (1.0 + ez)


def p_predator(u: float, s: float, theta: float) -> float:
    return logistic(s * (u - theta))

def fecundity(b0: float, kappa: float, pdev: float) -> float:
    return max(b0 * (1.0 - kappa * pdev), 0.0)

def predation_matrix_C(J: np.ndarray, P: np.ndarray, alpha: np.ndarray, h: np.ndarray) -> np.ndarray:
    """
    Multi-prey Holling-II.
    J: (n,) juveniles, P: (n,) predator adults, alpha/h: (n,n)
    Returns C: (n,n) with C[k,i] consumption by predator k on juvenile i.
    """
    n = J.shape[0]
    C = np.zeros((n, n), dtype=float)
    for k in range(n):
        denom = 1.0 + np.sum(h[k, :] * alpha[k, :] * J)
        denom = max(denom, 1e-12)
        C[k, :] = (alpha[k, :] * P[k] * J) / denom
    return C


def make_env_schedule(switch_times: Sequence[float], values: Sequence[int]) -> Callable[[float], int]:
    st = np.array(switch_times, dtype=float)
    vv = np.array(values, dtype=int)

    if st.ndim != 1 or vv.ndim != 1:
        raise ValueError("switch_times and values must be 1D.")
    if len(st) != len(vv):
        raise ValueError("len(values) must equal len(switch_times).")
    if not np.all(np.diff(st) >= 0):
        raise ValueError("switch_times must be sorted ascending.")
    if not np.all(np.isin(vv, [0, 1])):
        raise ValueError("values must be 0/1.")

    def e_of_t(t: float) -> int:
        idx = np.searchsorted(st, t, side="right") - 1
        idx = int(np.clip(idx, 0, len(vv) - 1))
        return int(vv[idx])

    return e_of_t

def default_params(n: int = 10, alpha: float = 0.8, handling_time: float = 0.1, seed: int = 0) -> Params:
    rng = np.random.default_rng(seed)
    p = Params(n=n)

    alpha = np.full((n, n), alpha, dtype=float)
    np.fill_diagonal(alpha, 0.0)
    p.alpha = alpha

    p.h = np.full((n, n), handling_time, dtype=float)

    # Strategy targets (per species)
    p.u0 = np.full(n, -0.5, dtype=float)
    p.u1 = np.full(n, 4.0, dtype=float)

    # Strategy modes + taus (per species)
    p.tei = np.ones(n, dtype=int)               # 1 = allow gradual changes (see odes below)
    p.tau_up = np.full(n, 1.0, dtype=float)     # when u* > u (upshift)
    p.tau_down = np.full(n, 10.0, dtype=float)  # when u* <= u (downshift)

    return p


def odes(t: float, yvec: np.ndarray, p: Params, env: Callable[[float], int]) -> np.ndarray:
    n = p.n
    expected = 1 + 4 * n
    if yvec.shape[0] != expected:
        raise ValueError(f"Expected state length {expected}, got {yvec.shape[0]}")

    y = float(yvec[0])

    # densities used in rates
    J = np.maximum(yvec[1:1+n], 0.0)
    Ppred = np.maximum(yvec[1+n:1+2*n], 0.0)
    Nad = np.maximum(yvec[1+2*n:1+3*n], 0.0)
    u = yvec[1+3*n:1+4*n]  # strategy can be negative

    A = Ppred + Nad
    e = int(env(t))
    if e not in (0, 1):
        raise ValueError("env(t) must return 0 or 1.")

    fr = f_resource(y, p.H)

    # Predator proportions and fecundities (shared s,theta,kappa,b0)
    pdev = np.array([p_predator(ui, p.s, p.theta) for ui in u], dtype=float)  # (n,)
    b = np.array([fecundity(p.b0, p.kappa, pi) for pi in pdev], dtype=float)  # (n,)

    # Predation and juvenile losses
    C = predation_matrix_C(J, Ppred, p.alpha, p.h)
    pred_loss = np.sum(C, axis=0)  # (n,)

    # Juvenile dynamics
    dJ = b * fr * A - p.m * fr * J - p.dJ * J - pred_loss

    # Adult type dynamics
    dP = pdev * p.m * fr * J - p.dA * Ppred
    dN = (1.0 - pdev) * p.m * fr * J - p.dA * Nad

    # Resource dynamics
    dy = p.rho * (p.K_R - y) - (p.cJ * fr * np.sum(J) + p.cA * fr * np.sum(A))

    # Strategy targets by environment
    u_star = p.u0 if e == 0 else p.u1  # (n,)

    # Direction-dependent taus
    tau = np.where(u_star > u, p.tau_up, p.tau_down)  # (n,)

    du = (u_star - u) / tau
    if p.tei is not None:
        tei = np.asarray(p.tei, dtype=int)
        if tei.shape != (n,) or not np.all(np.isin(tei, [0, 1])):
            raise ValueError("p.tei must be length-n with entries {0,1}.")
        du = np.where(tei == 0, 0.0, du)

    return np.concatenate(([dy], dJ, dP, dN, du))


def simulate(
    p: Params,
    env: Callable[[float], int],
    y0: Optional[np.ndarray] = None,
    t_span: Tuple[float, float] = (0.0, 300.0),
    n_points: int = 5000,
    method: str = "BDF",
) -> solve_ivp:
    n = p.n
    if y0 is None:
        # default initial conditions
        y_init = 10.0
        J_init = np.full(n, 5.0, dtype=float)
        P_init = np.full(n, 0., dtype=float)
        N_init = np.full(n, 0., dtype=float)
        u_init = p.u0.copy() if p.u0 is not None else np.zeros(n, dtype=float)
        y0 = np.concatenate(([y_init], J_init, P_init, N_init, u_init))

    t_eval = np.linspace(t_span[0], t_span[1], n_points)
    sol = solve_ivp(
        fun=lambda t, yvec: odes(t, yvec, p, env),
        t_span=t_span,
        y0=np.array(y0, dtype=float),
        t_eval=t_eval,
        method=method,
        rtol=1e-7,
        atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(f"Integration failed: {sol.message}")
    return sol