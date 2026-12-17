# Exact Pareto fronts for distribution network reconfiguration: code and data

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25312330.svg)](https://doi.org/10.5281/zenodo.25312330)

This repository holds the code and data for the paper

> **Exact Pareto fronts from exhaustive radial topology enumeration as ground truth for benchmarking multi objective metaheuristics in distribution network reconfiguration**
> K. Rajalakshmi (Easwari Engineering College, Chennai) and R. Augustian Isaac (Saveetha Engineering College, Chennai)

The code lists every radial (spanning-tree) configuration of the IEEE 33-bus and 69-bus feeders. It runs a power flow and a reliability evaluation on each one and extracts the exact Pareto fronts for loss and reliability objectives. These fronts are then the ground truth for benchmarking multi-objective metaheuristics: six pymoo MOEAs with three encodings, random search and Pareto local search (PLS). Run 1 is the original benchmark. Run 2 is a pre-registered re-run with unique-evaluation accounting, equal light tuning and seven instances. The repository includes every raw run record, statistics table and figure, so all numbers in the paper can be checked or regenerated. Only open-source software is used.

## Key numbers

All values are copied from `results/RESULTS_SUMMARY.md` (run 1) and `results/run2/RESULTS_SUMMARY_RUN2.md` (run 2). Those files name the source file and column for each number.

**Enumeration (exhaustive, completeness checked against the matrix-tree theorem)**

| feeder | buses / branches / m | candidate m-subsets | radial | PF non-converged | feasible (PF) | Vmin >= 0.90 | time (4 processes) |
|---|---|---|---|---|---|---|---|
| 33 | 33 / 37 / 5 | 376,992 | 50,751 | 6,073 | 44,678 | 11,394 | 0.60 s + 7.25 s = 7.84 s |
| 69 | 69 / 73 / 5 | 4,187,106 | 407,924 | 17,703 | 390,221 | 121,103 | 6.44 s + 119.43 s = 125.88 s |

- 33-bus minimum loss 139.5513 kW, open {7, 9, 14, 32, 37} (unique). Base case (open 33-37): 202.677 kW.
- 69-bus minimum loss 99.6189 kW, with 4 tied optima open {14, x, 61, 69, 70}, x in {55, 56, 57, 58}. Base case (open 69-73): 224.992 kW.
- 118-bus matrix-tree count 4,460,226,199,546,680 (about 4.46e15). The code counts these configurations but does not enumerate them.

**Exact Pareto fronts (R0 reliability parameters, `results/fronts_summary.csv`)**

| feeder | objective set | front configurations | ideal (loss kW, rel.) | nadir (loss kW, rel.) |
|---|---|---|---|---|
| 33 | F2E (loss, ENS) | 13 | 139.55, 40,073.9 kWh/yr | 176.47, 44,616.9 kWh/yr |
| 33 | F2S (loss, SAIDI) | 13 | 139.55, 10.783 h | 176.47, 12.008 h |
| 33 | F3 (loss, ENS, SAIDI) | 13 | | |
| 69 | F2E | 20 | 99.62, 62,135.1 kWh/yr | 134.42, 66,438.3 kWh/yr |
| 69 | F2S | 23 | 99.62, 16.336 h | 134.42, 17.448 h |
| 69 | F3 | 28 | | |

- The fronts are tiny: 13 of 44,678 feasible configurations (0.029 %) for 33-bus and 20 of 390,221 (0.0051 %) for 69-bus. The Vmin >= 0.90 p.u. constraint is never active on any front.
- Sensitivity (F2E front size): 33-bus R0/R1/R2 = 13 / 5 / 16. 69-bus R0/R1/R2 = 20 / 292 configurations (42 vectors) / 12.
- Run 2 recomputed all 7 benchmark fronts and found them identical to run 1. Their sizes are 13, 5, 16, 20, 42 vectors (292 configurations), 12 and 28.

**Benchmarks**

- Run 1: 22 variants x 30 seeds x 2 feeders = 1,320 runs on F2E. Under raw-evaluation accounting, PLS found the complete 69-bus front in 30/30 runs (median 1,588.5 evaluations). With random-key (E2) encoding, no MOEA found the full 33-bus front in any of 180 runs.
- Run 2: 3,570 runs on 7 instances. Under unique-evaluation accounting and after equal tuning, PLS no longer wins clearly. At every large budget it ties with the E1R MOEAs at median HV ratio 1.0. On 33-R0 at 10k it is significantly worse than 9 of 18 MOEA variants. The encoding effect appears in completeness (mean fraction found, E1R vs E2: for example 69-R0 0.979 vs 0.818) rather than in HV. All 10 run-2 gates pass (`results/run2/GATES_RUN2.md`).

## Repository layout

```
README.md  LICENSE  CITATION.cff  .zenodo.json  requirements.txt  .gitignore
data/                  MATPOWER feeders: case33bw.m, case69.m (5 tie lines added in src/feeders.py), case118zh.m
src/                   run-1 code (see src/README.md)
  core.py              feeder loading, GF(2) cotree enumeration, matrix-tree count, batched sweep, reliability
  dnr.py, feeders.py   MATPOWER loader / reference power flow and 69-bus tie data (from the authors' earlier repository)
  pareto.py            exact non-dominated filtering
  s1_enumerate.py      enumeration + power flow + reliability -> results/configs_{33,69}.parquet
  s1b_nonconv_check.py diagnosis of power-flow non-convergence
  s2_fronts.py         exact fronts -> results/front_*.csv, fronts_summary.csv
  s2b_sensitivity.py   reliability-parameter sensitivity
  s3_benchmark.py      run-1 MOEA benchmark (1,320 runs)
  s4_stats.py          Friedman / Wilcoxon-Holm / A12 / bootstrap
  s5_figures.py        figures/*
  s6_meta.py           results/run_meta.json
  smoke_test.py        fast 33-bus check (added for this release)
  run2/                run-2 code; entry point run2/run_all.sh (r1_checks ... r7_docs, common2.py)
results/               run-1 outputs: configuration tables (parquet), fronts, raw metrics, stats,
                       MODEL_SPEC.md, RESULTS_SUMMARY.md, run_meta.json
results/run2/          run-2 outputs: PROTOCOL.md, RESULTS_SUMMARY_RUN2.md, GATES_RUN2.md, RUN2_vs_RUN1.md,
                       raw_*.csv, curves_*.csv.gz, tuning, mechanisms, stats, run_meta.json (with SHA-256 checksums)
figures/               run-1 figures (fig_a ... fig_h), each as PDF, 300-dpi PNG and the CSV it is drawn from
figures/run2/          run-2 figures (fig_r2_*), PDF + PNG + CSV
logs/, logs/run2/      console logs of the runs that produced the shipped results
```

`results/configs_33.parquet` and `results/configs_69.parquet` (3.8 MB and 23.9 MB) hold one row per radial configuration: the open branches, convergence flag, loss, Vmin, and ENS/SAIDI/SAIFI under R0-R2. Branch numbers are 1-based in MATPOWER file order, with ties appended last.

## Requirements

The runs used CPython 3.13.18 on Linux x86_64 (4 logical CPUs, 16 GB RAM). Package versions, as recorded in `results/run_meta.json` and `results/run2/run_meta.json`:

| package | version |
|---|---|
| numpy | 2.5.3 |
| scipy | 1.18.1 |
| pandas | 3.0.5 |
| pyarrow | 26.0.1 |
| networkx | 3.7 |
| matplotlib | 3.11.2 |
| pymoo | 0.6.2 |
| numba | 0.68.1 (required by pymoo's AGE-MOEA) |

```
pip install -r requirements.txt
```

## Reproducing the results

Run every command from the repository root. All paths are resolved relative to the repository, so the code needs no editing.

**Smoke test (about 10 s).** This re-enumerates the 33-bus feeder from scratch. It checks 50,751 radial configurations, the matrix-tree count, 6,073 non-converged power flows and the minimum loss of 139.55 kW at open {7, 9, 14, 32, 37}. It also compares the result with the shipped `results/configs_33.parquet` and writes nothing.
```
python src/smoke_test.py
```

**Run 1 (about 1 h on 4 cores).** Each step overwrites the corresponding shipped file.
```
python src/s1_enumerate.py          # ~2.5 min: enumeration + PF + reliability, both feeders
python src/s1b_nonconv_check.py     # ~5 min
python src/s2_fronts.py             # exact fronts (each <= 3.2 s)
python src/s2b_sensitivity.py
python src/s3_benchmark.py 4        # ~45 min: 1,320 runs (1,669 s wall on 4 processes); add --quick for 2 seeds
python src/s4_stats.py
python src/s5_figures.py
python src/s6_meta.py
```

**Run 2 (about 7 h on 4 cores; the benchmark stage r3 takes most of it).** This needs the run-1 tables in `results/`, which are shipped.
```
bash src/run2/run_all.sh 4 STANDARD_RUN
```
Outputs go to `results/run2/`, `figures/run2/` and `logs/run2/` under the repository root. Set `PARETO_OUT=/other/dir` to write them somewhere else. The benchmark stage stores each finished run in `cache_run2/bench/` (git-ignored) and resumes from it. Delete that folder for a from-scratch run. The runs are deterministic given the seeds (tuning 100-104, benchmark 0-29, mechanisms 2026). Only the wall-clock and CPU-time columns differ between executions (`results/run2/determinism_check.csv`).

## Reliability model and assumptions

The full specification is in `results/MODEL_SPEC.md`.

- **Fault model.** There is one feeder breaker at the substation, and every branch is switchable. Faults are single and non-overlapping. A permanent fault on in-service branch b trips the breaker and interrupts all customers. Customers upstream of b are restored after switching time s. Customers downstream of b stay out for the repair time r_b. Backfeed restoration through tie switches is not modelled.
- **Indices.** U_i = sum over in-service b of lambda_b * (r_b if bus i is downstream of b, else s) (h/yr). ENS = sum_i L_i U_i (kWh/yr). SAIDI = sum_i N_i U_i / sum_i N_i (h/customer.yr). SAIFI = sum over in-service b of lambda_b. SAIFI is stored but not used as an objective.
- **Parameter sets.** No verifiable per-branch failure-rate table exists for these feeders, so the model is parametric:

| set | lambda_b (f/yr) | r_b (h) | s (h) | customers N_i |
|---|---|---|---|---|
| R0 (base) | linear in \|Z_b\| from 0.1 (smallest) to 0.4 (largest), all branches incl. ties | 6 | 1 | max(1, round(P_i / 10 kW)) for load buses, 0 otherwise |
| R1 | uniform 0.25 | 6 | 1 | as R0 |
| R2 | proportional to resistance, mean 0.1 | 5 | 0.5 | 1 per load bus |

- R0 follows Gautam, Bhusal and Benidris (arXiv:2305.01180) for the impedance-linear failure rate and the 6 h repair time. The switching time and the customer model are the authors' assumptions.
- **Power flow.** Loads are constant-power and the slack voltage is 1.0 p.u. The backward/forward sweep is written in path-matrix form, with tolerance 1e-10 p.u. and at most 500 iterations. A configuration whose sweep does not converge is treated as infeasible. The check in `results/pf_nonconvergence_check.json` shows that these configurations lie beyond voltage collapse at nominal load and cannot affect the fronts.
- **Objectives.** F2E = (loss, ENS_R0) is the primary benchmark problem. F2S = (loss, SAIDI_R0) and F3 = (loss, ENS_R0, SAIDI_R0). U means power flow converged; V90 adds Vmin >= 0.90 p.u. Objectives are rounded before dominance testing (loss and ENS to 1e-6, SAIDI to 1e-9), and ties are reported.
- **Robustness.** Some conclusions hold for all three parameter sets: tiny fronts, the minimum-loss configuration as a front end point, and an inactive Vmin constraint. Others do not: which configurations are Pareto-optimal (Jaccard vs R0 as low as 0.047), and the front size.

## Note on the pymoo SPEA2 fix (run 2, deviation D1)

pymoo 0.6.2 builds SPEA2 with a single module-level default `SPEA2Survival(normalize=True)` object. Its `HyperplaneNormalization` state (ideal, nadir and extreme points) persists across algorithm instances in the same worker process. Every SPEA2 run therefore depended on the runs executed earlier in that process. This was detected when a 3-objective SPEA2 run crashed on a 2-objective ideal point left over from an earlier run.

The run-2 code fixes this: `src/run2/common2.py` (`make_alg`) passes a fresh `SPEA2Survival(normalize=True)` to each run. All 45 SPEA2 tuning runs and all SPEA2 benchmark runs were re-run with the fix. After the fix, the tuned setting for SPEA2/E1P changed from S3 to S1. The other pymoo survival objects used were checked and hold no cross-run state. Run-1 SPEA2 results were produced before the fix and are kept as published. See `results/run2/PROTOCOL.md`, section DEVIATIONS.

Anyone using pymoo 0.6.2's SPEA2 in a long-lived process should pass a fresh survival object per run.

## How to cite

Please cite the paper and this repository. Citation metadata is in `CITATION.cff`, and GitHub shows a "Cite this repository" button for it.

> K. Rajalakshmi, R. Augustian Isaac. *Exact Pareto fronts from exhaustive radial topology enumeration as ground truth for benchmarking multi objective metaheuristics in distribution network reconfiguration: code and data* (v1.0.0), 2026. https://github.com/IsaacJournals/dnr-exact-pareto-benchmark. https://doi.org/10.5281/zenodo.25312330

## License

The code and data produced by this project are released under the MIT License (see `LICENSE`), copyright (c) 2026 K. Rajalakshmi and R. Augustian Isaac. The MATPOWER feeder files in `data/` keep their original licence (BSD 3-clause, MATPOWER project).
