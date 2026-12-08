"""
precompute_model.py -- the slow (minutes, not hours) model computations behind main Figs. 2h, 3a-c and 4d,
written as CSV to data/model/. The notebooks read these files; set RECOMPUTE = True in a notebook (or run
this script) to regenerate them.

    python precompute_model.py            # everything
    python precompute_model.py fstar      # only Fig. 3a-c
    python precompute_model.py fig2h fig4d
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import isolate_competition as IC   # noqa: E402
import theory_utils as TU          # noqa: E402

MODEL = HERE.parent / "data" / "model"
FSTAR_KAPPAS = (0.05, 0.2, 0.4)
U_GRID = np.linspace(-6, 6, 25)


def fstar_path(kappa):
    return MODEL / f"fig3_fstar_kappa_{kappa:g}.csv"


def save_fstar(F, kappa):
    """Rows: invader (minority) strategy u_B; columns: resident strategy u_A."""
    df = pd.DataFrame(F, index=pd.Index(U_GRID, name="u_B"), columns=[f"{u:g}" for u in U_GRID])
    df.to_csv(fstar_path(kappa), float_format="%.6g")


def load_fstar(kappa):
    df = pd.read_csv(fstar_path(kappa), index_col=0)
    return df.index.values, df.columns.astype(float).values, df.values


def run_fstar():
    for k in FSTAR_KAPPAS:
        F = IC.fstar_grid(U_GRID, k)
        save_fstar(F, k)
        print(f"f* grid kappa={k}: f*(6|-6)={F[-1, 0]:.3f}  f*(6|0)={F[-1, 12]:.3f}  -> {fstar_path(k).name}",
              flush=True)


def run_fig2h():
    df = TU.max_fitness_scan()
    df.to_csv(MODEL / "fig2h_max_fitness.csv", float_format="%.8g")
    print("Fig. 2h ->", MODEL / "fig2h_max_fitness.csv", df.shape, flush=True)


def run_fig4d():
    df = TU.tau_scan()
    df.to_csv(MODEL / "fig4d_tau_scan.csv", index=False, float_format="%.8g")
    print("Fig. 4d ->", MODEL / "fig4d_tau_scan.csv", df.shape, flush=True)


if __name__ == "__main__":
    MODEL.mkdir(parents=True, exist_ok=True)
    jobs = dict(fstar=run_fstar, fig2h=run_fig2h, fig4d=run_fig4d)
    for name in sys.argv[1:] or jobs:
        jobs[name]()
