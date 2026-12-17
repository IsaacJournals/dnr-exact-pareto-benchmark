# Exact Pareto fronts for DNR: code

Python 3.13; numpy, scipy, pandas, pyarrow, networkx, matplotlib, pymoo 0.6.2 (+ numba, required by pymoo's AGE-MOEA).
Exact versions: `results/run_meta.json` and `requirements.txt`.

Layout expected (paths are relative to the folder containing `src/`):
```
src/      code (dnr.py and feeders.py are copied unmodified from the sibling IGTOA repository)
data/     case33bw.m, case69.m, case118zh.m (MATPOWER)
results/  outputs
figures/  outputs
logs/     logs
```

Re-run (4 cores; total about 1 h):
```
pip install -r requirements.txt
python src/smoke_test.py            # 33-bus re-enumeration check (~10 s), writes nothing
python src/s1_enumerate.py          # enumeration + power flow + reliability -> results/configs_{33,69}.parquet (~2.5 min)
python src/s1b_nonconv_check.py     # diagnosis of power-flow non-convergence (~5 min)
python src/s2_fronts.py             # exact fronts -> results/front_*.csv, fronts_summary.csv
python src/s2b_sensitivity.py       # reliability-parameter sensitivity -> results/sensitivity_fronts.csv
python src/s3_benchmark.py 4        # MOEA benchmark, 1320 runs -> raw_metrics.csv, anytime_curves.csv.gz (~45 min)
python src/s4_stats.py              # Friedman/Wilcoxon-Holm/A12/bootstrap -> stats_*.csv, aggregate_metrics.csv
python src/s5_figures.py            # figures/*.pdf|png|csv
python src/s6_meta.py               # results/run_meta.json
```
`python src/s3_benchmark.py 4 --quick` runs 2 seeds only (smoke test).

Modules: `core.py` (feeder loading, GF(2) cotree enumeration, matrix-tree count, batched path-matrix
backward/forward sweep, reliability indices), `pareto.py` (exact non-dominated filtering).
Model assumptions: `results/MODEL_SPEC.md`.
