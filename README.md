# Reproducibility code — *The zero-to-k inflated compound Poisson–gamma model* (Z_kIPG)

This repository regenerates every number, table and figure of the revised manuscript
submitted to *Mathematics* (MDPI). Every random quantity is driven by an explicit NumPy
`default_rng` seed, listed below; XGBoost models use `seed=1` with `tree_method='hist'`.

## Environment

Results were produced with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, pandas 3.0.5,
XGBoost 3.4.1 and Matplotlib 3.11.2 on a 2-core Linux machine (see `requirements.txt`).
Optimiser output can differ in the last digit with other BLAS/NumPy versions; the
boosted models can differ slightly with another XGBoost version.

```bash
pip install -r requirements.txt
```

## Data

`data/DataCar.csv` is the `dataCar` portfolio of the R package **insuranceData**
(de Jong and Heller, 2008), 67,856 policies, exported with `;` as separator and `,` as
decimal mark. `data/export_datacar.R` re-creates it from R. Another location can be given
with the environment variable `DATACAR_CSV`.

## Two ways to run

```bash
bash run_all.sh            # fast (< 1 min): rebuild every table/figure from the cached results
bash run_all.sh full       # recompute everything from scratch (several hours on 2 cores)
```

All cached intermediate results are included (`sec6_simulation/results*/`,
`sec6_simulation/lowfreq_schemeA/res_*.jsonl`, `sec7_datacar/*.pkl`, `sec7_datacar/cv/`,
`sec7_datacar/semisyn/`), so the fast mode reproduces the paper exactly without refitting.
The generated LaTeX and the figure go to `outputs/` (and, for Sections 6–7, next to the scripts).

## Map: paper item → script → seed

### Sections 2–5 (theory; deterministic except where stated) — `sec2-5_theory/`

| Paper item | Script | Seed / notes |
|---|---|---|
| Table 2 (χ̄² mixing weights, k = 1; exact critical values; true size of the binomial test) | `table2_chibar_weights.py` | closed form; Monte Carlo check in the caption: `default_rng(2026)`, 2×10⁴ draws, λ = 0.05 → ϖ₀ ≈ 0.012, c₀.₀₅ ≈ 5.09, size 7.8 % |
| Remark 5 (effective sample size; small-λ relative errors +2.4/+6.9/+18.0 %; bound 0.409) | `remark_effective_n.py` | deterministic (closed form vs finite differences) |
| Remark 6 (conditioning of Scheme B information: ϱ_min, κ) | `remark_conditioning.py` | deterministic quadrature (~10 s) |
| Remark 10 (variance gap 0.0497 vs 5.03×10⁻⁵, ratio ≈ 990, factor 31.5; λ = 0.2: 148, 12.2) | `remark_variance_gap.py` | deterministic |

### Section 6 (Monte Carlo) — `sec6_simulation/`

| Paper item | Script(s) | Seed |
|---|---|---|
| Table 3 (Scheme B information sweep), Table 5 (Cramér–Rao bounds) | `cr_tables.py` → `cr.json` | deterministic quadrature |
| Tables 4, 6–10 and all Section 6 in-text numbers | `run.py` (Scheme B, R = 1000) → `results/`; `simA.py` (Scheme A) → `resultsA/`; then `build.py` → `sec6_new.tex` | replication r of scenario `id` at size m: `default_rng([20261219, id, m, r])` |
| Table 11 (Scheme A low-frequency boundary LR test, R = 1000) | `lowfreq_schemeA/run.py sc m 1000` (sc = 0,1,2; m = 10000, 47500) → `res_sc_m.jsonl`; `lowfreq_schemeA/agg.py`; LaTeX rows in `sec7_datacar/tables_revision.py` | `default_rng([77, sc, m, rep])` |
| Section 6.1, currency invariance of the Laplace statistics (max. relative change 1.9×10⁻⁵ < 2×10⁻⁵) | `scale_invariance.py` | `default_rng([20261219, 99, r])`, r = 0..7 |

`run.py Rmax blk [S0,S1,...]` and `simA.py R S3,S5,S6` append to the `.jsonl` files; the
seed depends only on the replication index, so the block size does not change the results.

### Section 7 (dataCar) — `sec7_datacar/`

Original 70/30 split: `lib.split(seed=20261220)`; validation part (20 % of training) for
tuning boosted models: `default_rng(3)`; bootstrap of the hold-out Gini index (SEs in
Table 13): `default_rng(7)`, 1000 resamples.

| Paper item | Script(s) (run in this order) | Output |
|---|---|---|
| Section 7 descriptive numbers; Table 13 Panel II; Table 16 (inflation weights) | `step1.py` | `step1.pkl` |
| Table 13 Panel I (Tweedie GLM, p̂ = 1.57); Table 14 (Wald test of proportional slopes, Bonferroni); sequential boundary tests; profile CIs of Table 16; Table 17 (free coefficient on log e); Hurdle refit | `step2.py`, `step2b.py` | `step2.pkl` |
| Table 13 Panel III (Poisson/Multinomial/CPG-XGBoost, hybrids k = 0,1,2) | `ml_run.py` (uses `hyb.py`) | `ml.pkl`, `hyb{0,1,2}.pkl` |
| Table 21 (direct XGBoost with Z_kIPG loss, Scheme A) | `ex1.py const` and `ex1.py` | `ex1c.pkl`, `ex1.pkl` |
| Table 22 (Scheme B EM-XGBoost vs EM-Tweedie) | `ex2.py -1,1` and `ex2.py 0,2` | `ex2_*.pkl` |
| Hold-out metrics and Gini SEs of Table 13; Figure 1 bootstrap | `evalm.py`, `evalx.py`, `eval2.py` | `eval.pkl`, `eval2.pkl` |
| Paragraph 5: unpenalised truncated-Poisson estimator (198 policies, Gini 11.7 %) | `evalt.py` | `tp.pkl` |
| Paragraph 5: regularised truncated-Poisson estimator (κ = 10⁴, ℓ = −5266.1, Gini 22.1 %) | `tp_ridge.py` | `tp_ridge.pkl` |
| Paragraph 7: Shapley values (\$22.97 … \$4.44; agecat = 1: \$94.90 [80.10, 111.10]) | `shap.py` (`default_rng(11)` sample of 400+50 policies, bootstrap `default_rng(5)`) | `shap.pkl` |
| Paragraph 8: log-likelihood gain of XGB-Z₁IPG, paired bootstrap [0.7, 21.0] | `llpair.py` | `llpair.pkl` |
| Table 13 new rows (Tweedie GLM with free log e, Tweedie XGBoost, Z₁IPG with w(log e)); Table 17 last row | `newrows.py` | `newrows.pkl` |
| Tables 18–19 (20 repeated random splits, corrected resampled t) | `cv10.py 1 2 … 20` then `cv_agg.py` | `cv/cv_<seed>.pkl`, `cv_agg.pkl`; split seeds 1–20 |
| Exposure effect in the severity: Table 20 (same 20 splits, Gamma GLM with log e) | `sev_exposure.py cv 1 2 … 20`, then `sev_exposure.py agg` | `cv_sev/sev_<seed>.pkl`, `sev_agg.pkl` |
| Table 15 (robust and exposure-adjusted Wald tests), severity coefficient of log e, Gamma diagnostics | `sev_exposure.py wald`; `wald_k1.py` (row k = 1) | `sev_wald.pkl`, screen output |
| Table 12 (semi-synthetic Scheme A at the dataCar design, R = 1000) | `semisyn.py 0 250`, `semisyn.py 250 500`, then `semisyn_agg.py` | `semisyn/ss_*.pkl`, `semisyn_agg.pkl`; replication `default_rng([20261221, rep])` |
| Figure 1 (ordered Lorenz curves; 500-resample band) | `fig_lorenz2.py` | `Lorenz_curve_revised.pdf/.png`; `default_rng(7)` |
| LaTeX of Tables 13, 14, 16, 17, 21, 22 and Section 7 in-text numbers (original analysis) | `build7.py`, `gen_add.py` | `sec7_new.tex`, `sec7_boost_addendum.tex` |
| LaTeX of Tables 11, 12, 18, 19, the new rows of Tables 13 and 17, NB2/GP rows with two decimals, paragraph-5 numbers | `tables_revision.py` | `outputs/tables_revision.tex` |

Note: `sec6_new.tex`, `sec7_new.tex` and `sec7_boost_addendum.tex` are generated from the
templates of the first version of the paper. Their tables and numbers are those of the revised
paper; the surrounding text was later edited by hand, and some single-split tables they contain
(bootstrap pairwise differences, Shapley table) were replaced in the revision by Tables 18–19
and by text.

## Approximate run times (2 cores)

| Step | Time |
|---|---|
| `sec2-5_theory/*` | < 1 min |
| Section 6 Scheme B (`run.py 1000 …`, all scenarios) | ~3 CPU-hours |
| Section 6 Scheme A (`simA.py`), low-frequency Scheme A (`lowfreq_schemeA`) | ~1 h |
| `step1.py`–`step2b.py` | ~10 min |
| `ml_run.py`, `ex1.py`, `ex2.py` | ~1 h |
| `cv10.py` (20 splits) | ~40 min |
| `semisyn.py` (1000 replications) | ~1 h |
| fast mode (`run_all.sh`) | < 1 min |
