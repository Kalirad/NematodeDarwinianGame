# Darwinian games 

This repository contains code and data associated with **Darwinian games in a cannibalistic polyphenism and its
transgenerational inheritance** by A. Kalirad, S. P. Quiobe, and R. J. Sommer.

The repository has two parts:

* **A mathematical model**, `code/nematode_game.py`. It is an eco-evolutionary ODE model of competing nematode isolates that share a
  bacterial resource. Each isolate has a plastic, partly inherited strategy that sets the probability of the predatory
  mouth form. Predatory adults kill the juveniles of other isolates, and producing them costs fecundity.
* **Experiments with statistical models**, in `code/exp_stats.py`, analysed with Bayesian models in PyMC:
  - lifetime reproductive success across induction and reversal;
  - brood size of predatory and non-predatory mothers.

## Quick start

```bash
conda env create -f environment.yml
conda activate ppa-darwinian-game
cd notebooks
jupyter lab            
```

The notebooks in this repository are stored with their outputs, so they can be read on GitHub without running anything.

## The notebooks

| Notebook | Reproduces | What it shows |
|---|---|---|
| `notebooks/main_theory.ipynb` | Figs. 2c–h, 3a–g, 4a–d | The model equations, a first simulation, invasion fitness and isolate contests, then every model panel. One replicate of the Fig. 3g sweep is recomputed and checked against the stored cluster result. |
| `notebooks/main_exp.ipynb` | Figs. 5b–g, 6b–j | The raw counts, the PyMC models (with equations) and the posteriors. Bayes factors are compared with the published values. Also gives the convergence diagnostics. |
| `notebooks/SI_figures.ipynb` | Supplementary Figs. 1–15, Tables 1–9 | The parameter table, the closed-form rare-invader analysis (checked against the numerical one), the complexity sweep with shared environments, the model diagrams, trace plots and posterior summaries, and the Bayesian power analysis. |

Each notebook has a switch at the top for rerunning the computationally expensive steps:

| Switch | Notebook | What it reruns |
|---|---|---|
| `RECOMPUTE = True` | `main_theory` | the scans of Figs. 2h, 3a–c and 4d (`code/precompute_model.py`) | 
| `REFIT = True` | `main_exp` | MCMC for all 8 models (NUTS, 4 chains × 12,000 draws); overwrites `data/posteriors/` | 
| `RECOMPUTE_POWER = True` | `SI_figures` | the power simulations (2000 experiments per point) |

The only computation that is not rerun from a notebook is the sweep behind Fig. 3g and Supplementary Fig. 2:
6000 simulations. It was run on a cluster; the scripts are in `cluster/`, and the results used in
the paper are in `cluster/results/` (see `cluster/README.md`). The notebooks draw the two panels from these results.

## Repository layout

```
├── README.md
├── environment.yml           conda environment (Python 3.11, numpy, scipy, pandas, matplotlib, seaborn, PyMC 5.22, ArviZ)
├── notebooks/                the three notebooks
├── code/
│   ├── nematode_game.py      THE MODEL: parameters (Params, default_params), ODEs (odes), integration (simulate)
│   ├── isolate_competition.py invasion fitness alpha(M), resident equilibria, critical frequency f*(u_B | u_A)
│   ├── rare_invader.py       closed-form invasion fitness of a rare isolate (Supplementary Note 1, Supp. Fig. 1)
│   ├── theory_utils.py       21-isolate community, per-capita growth rates, random environments, LZ complexity
│   ├── precompute_model.py   scans of Figs. 2h, 3a-c, 4d  ->  data/model/*.csv   (python precompute_model.py)
│   ├── exp_stats.py          data loaders, PyMC models, Savage-Dickey Bayes factors, power analysis
│   ├── exp_figures.py        Bayes-factor tables and the panels of Figs. 5, 6
│   └── si_reports.py         model diagrams, trace plots and posterior summary tables (Supp. Figs. 3-13)
├── cluster/                  sweep behind Fig. 3g / Supp. Fig. 2; results/ holds its output
├── data/
│   ├── experimental/         raw experimental counts (CSV)
│   ├── posteriors/           MCMC posteriors used in the paper (ArviZ NetCDF)
│   ├── model/                precomputed model results (CSV / JSON) and power-analysis results
│   └── reference/            values reported in the paper, used by the notebooks as checks
└── figures/                  output of the notebooks (main/, SI/)
```

## Data

### `data/experimental/`: raw experimental counts


| File | Figure | Rows | Columns |
|---|---|---|---|
| `fig5_LRS_F5Rev.csv` | 5b,d,f | 396 mothers | `Worm ID`, `Total` (lifetime progeny over 4 days), `Strain`, `Diet` (generation code; see below) |
| `fig5_LRS_F10Rev.csv` | 5c,e,g | 432 mothers | as above |
| `fig6_brood_replicate1_F5R{1,2,3}.csv` | 6 | 35 mothers each | `MF` (mouth form of the mother: `Eu` or `St`), `D1`–`D4` (progeny laid on days 1–4) |
| `fig6_brood_replicate2_F5R{1,2,3}.csv` | 6 | 15–20 mothers each | `Mouth-form`, `Line` (plate label; unnamed in the source sheet), `D1`–`D4`. In F5R3, `D3` counts days 3 and 4 together. |

Generation codes in `Diet`:
- `P0`: naive, on *E. coli* OP50.
- `F<k>N`: the k-th generation on *Novosphingobium*.
- `F<k>R<j>`: the j-th generation back on *E. coli* after k generations on *Novosphingobium*.


`notebooks/main_exp.ipynb` shows every file.

### `data/posteriors/`: the posteriors of the paper

These are ArviZ InferenceData files (NetCDF) with the posterior, sample statistics and observed data of every model.
They were sampled with PyMC 5.22: NUTS, 4 chains × 12,000 draws after 2,000 tuning steps, target acceptance 0.9,
`random_seed = 42`.

| Files | Model |
|---|---|
| `fig5_F5Rev.nc`, `fig5_F10Rev.nc` | negative binomial regression of LRS on generation |
| `fig6_<generation>_daily.nc`, `fig6_<generation>_lifetime.nc` | negative binomial model of brood size (Eu vs St; two replicates; per day or summed) |

### `data/model/`: precomputed model results

| File | Figure | Made by |
|---|---|---|
| `fig2h_max_fitness.csv` | 2h | `precompute_model.py fig2h`: rows κ (100 values in [0, 0.6]), columns isolate strategy u; maximum per-capita growth rate |
| `fig3_fstar_kappa_{0.05,0.2,0.4}.csv` | 3a–c | `precompute_model.py fstar`: rows u_B, columns u_A; critical frequency f*(u_B \| u_A) |
| `fig3ef_environments.json` | 3e,f | seeds 0 and 8 of the random environment generator, with the exact switch times |
| `fig4d_tau_scan.csv` | 4d | `precompute_model.py fig4d`: τ_down of isolate b × κ; growth-rate ratios and relative biomass |
| `power/power_fig5_*.csv`, `power/power_fig6_*.csv` | Supp. 14, 15 | `exp_stats.simulate_power`: power curves vs true rate ratio and sample size, retrospective power, null BF distribution |

### `data/reference/`

These are the Bayes factors and estimates reported in the paper:
- `bayes_factors_fig5.csv`
- `power_summary_fig6.csv`



