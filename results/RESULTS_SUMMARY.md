# Results summary

Every number below is copied from the file and column named next to it. Model and assumptions: `MODEL_SPEC.md`. Re-run instructions: `../src/README.md`. Hardware, versions and seeds: `run_meta.json`.

## 1. Sanity checks (all passed)
| check | value | source |
|---|---|---|
| 33-bus radial configurations (enumerated) | 50,751 | `enumeration_summary.json` `n_radial` |
| 33-bus matrix-tree count | 50,751 | `enumeration_summary.json` `matrix_tree_count`; `spanning_tree_counts.csv` |
| 69-bus radial configurations (enumerated) | 407,924 | `enumeration_summary.json` `n_radial` |
| 69-bus matrix-tree count | 407,924 | same |
| union-find re-check of 2000 sampled accepted sets | true (both feeders) | `uf_check_accepted_2000` |
| 33-bus min loss | 139.5513 kW, open {7, 9, 14, 32, 37} (unique) | `min_loss_kw`, `min_loss_open`, `min_loss_ties_open` |
| 33-bus base case (open 33-37) | 202.677 kW, Vmin 0.91309 p.u. | `base_loss_kw`, `base_vmin` |
| 69-bus min loss | 99.6189 kW; 4 tied optima, open {14, x, 61, 69, 70} with x in {55, 56, 57, 58} (includes the sibling paper's {14,57,61,69,70}) | `min_loss_ties_open` |
| 69-bus base case (open 69-73) | 224.992 kW, Vmin 0.90919 p.u. | `base_loss_kw`, `base_vmin` |
| batched sweep vs reference `dnr.pf` | identical loss (max abs diff 0.0 kW on 3000 configurations; done interactively during development, see MODEL_SPEC) | — |

## 2. Enumeration and scaling
| feeder | buses / branches / m | candidate m-subsets | radial | PF non-converged | feasible (PF) | Vmin >= 0.90 | time: enumeration + PF/reliability (4 processes) |
|---|---|---|---|---|---|---|---|
| 33 | 33 / 37 / 5 | 376,992 | 50,751 | 6,073 | 44,678 | 11,394 | 0.70 s + 7.25 s = 7.84 s |
| 69 | 69 / 73 / 5 | 4,187,106 | 407,924 | 17,703 | 390,221 | 121,103 | 6.44 s + 119.43 s = 125.88 s |

Sources: `enumeration_summary.json` (`n_candidate_subsets`, `n_radial`, `n_pf_nonconverged`, `n_vmin_ge_090`, `t_enumerate_s`, `t_powerflow_reliability_s`); feasible counts from `fronts_summary.csv` `n_feasible`. The 69-bus candidates are all C(57,5) 5-subsets of the 57 non-bridge branches.

Matrix-tree counts (`spanning_tree_counts.csv` `spanning_trees`): 33-bus 50,751; 69-bus 407,924; 118-bus 4,460,226,199,546,680 (4.46e15, log10 = 15.65). At the measured 69-bus throughput (125.9 s for 407,924 configurations, about 0.31 ms per configuration on 4 processes) the 118-bus space would need on the order of 1.4e12 s (about 44,000 years); this is an extrapolation, not a measurement.

Power-flow non-convergence (`pf_nonconvergence_check.json`): of 200 sampled non-converged configurations, 0 (33-bus) and 1 (69-bus) converged with 5000 iterations; the largest converging uniform load scale was < 1 for 100 % (33) and 99.5 % (69) of the sample (median 0.859 and 0.933), i.e. voltage collapse. Converged configurations that needed > 100 iterations all have losses >= 1446 kW (33) / 2024 kW (69), far above the front.

Wall-clock, enumeration vs MOEA (`run_meta.json`, `raw_metrics.csv` `wall_s_full_run`, budget_level = large): a single benchmark run (lookup-based evaluations) has median wall time 2.31 s (33-bus, 10,000 evals) and 6.22 s (69-bus, 25,000 evals); slowest variant MOEA/D (~20 s on 69-bus). With real power flows at the enumeration's per-configuration cost, one 25,000-evaluation 69-bus run would cost about 25,000 x 0.31 ms = 7.7 s on 4 processes, so the complete enumeration (125.9 s) costs about as much as 16 such MOEA runs, less than one 30-seed experiment for a single algorithm. The full benchmark (1,320 runs) took 1,669 s on 4 processes (`logs/s3_benchmark.log`, line `total`).

## 3. Exact Pareto fronts (`fronts_summary.csv`; members in `front_{feeder}_{objset}_{U|V90}.csv`)
| feeder | objective set | front configs | unique vectors | ties | ideal (loss kW, rel.) | nadir (loss kW, rel.) |
|---|---|---|---|---|---|---|
| 33 | F2E (loss, ENS) | 13 | 13 | 0 | 139.55, 40,073.9 kWh/yr | 176.47, 44,616.9 kWh/yr |
| 33 | F2S (loss, SAIDI) | 13 | 13 | 0 | 139.55, 10.783 h | 176.47, 12.008 h |
| 33 | F3 (loss, ENS, SAIDI) | 13 | 13 | 0 | | |
| 69 | F2E | 20 | 20 | 0 | 99.62, 62,135.1 kWh/yr | 134.42, 66,438.3 kWh/yr |
| 69 | F2S | 23 | 23 | 0 | 99.62, 16.336 h | 134.42, 17.448 h |
| 69 | F3 | 28 | 28 | 0 | | |

- The Vmin >= 0.90 p.u. constraint is inactive on every front: the constrained (V90) and unconstrained (U) fronts are identical for every objective set and parameter set (`fronts_summary.csv`, compare rows U/V90), although only 11,394 / 44,678 (33) and 121,103 / 390,221 (69) feasible configurations satisfy it. Minimum Vmin on the R0 F2E fronts: 0.9245 (33) and 0.9263 (69) (`sensitivity_fronts.csv` `front_min_vmin`).
- Fronts are tiny: 13 of 44,678 feasible configurations (0.029 %) for 33-bus and 20 of 390,221 (0.0051 %) for 69-bus (`sensitivity_fronts.csv` `front_share_of_feasible_pct`).
- Trade-off magnitude (R0, `sensitivity_fronts.csv`): moving along the front from the min-loss end to the min-ENS end raises loss by 26.5 % (33) / 34.9 % (69) (`loss_increase_at_min_rel_pct`) and lowers ENS by 10.2 % (33) / 6.5 % (69) (`rel_reduction_vs_minloss_endpoint_pct`).
- 33-bus F3 = F2E = F2S as configuration sets (all 13 F3 points lie on both bi-objective fronts; `figures/fig_b_triobjective_front.csv` columns `on_F2E`, `on_F2S`). For 69-bus the tri-objective front (28) is larger than either bi-objective front.
- Front extraction time: <= 3.2 s for every set (`t_front_s`).
- Ties: none under R0 and R2; under R1 (uniform lambda) the 69-bus fronts contain 292 configurations but only 42 distinct objective vectors (`tied_configs` = 250), because swapping branches inside zero-load/uniform-rate segments leaves the objectives unchanged.

### Sensitivity to reliability parameters (`sensitivity_fronts.csv`, `figures/fig_h_*`)
| feeder | set | front configs (F2E) | Spearman(loss, ENS) over all feasible configs | Jaccard of front configs vs R0 |
|---|---|---|---|---|
| 33 | R0 | 13 | 0.960 | — |
| 33 | R1 | 5 | 0.921 | 0.125 |
| 33 | R2 | 16 | 0.937 | 0.8125 |
| 69 | R0 | 20 | 0.956 | — |
| 69 | R1 | 292 (42 vectors) | 0.932 | 0.047 |
| 69 | R2 | 12 | 0.966 | 0.28 |

Robust conclusions (hold for all three sets): loss and ENS/SAIDI are strongly positively rank-correlated over the whole space (rho 0.86-0.97 for ENS and SAIDI except 69-bus SAIDI_R2 0.55), so the fronts occupy a tiny fraction of the space (<= 0.075 %); the minimum-loss configuration value is always a front end-point (`minloss_on_front` = True); the Vmin constraint is never active on the front (`front_all_vmin_ge_090` = True). Not robust: which configurations are Pareto-optimal (Jaccard as low as 0.047) and the front size (5 to 292 configurations), so specific Pareto sets depend on the failure-rate model.

## 4. MOEA benchmark (problem F2E-U; 22 variants x 30 seeds x 2 feeders = 1,320 runs)
Files: `raw_metrics.csv` (per seed and budget), `anytime_curves.csv.gz` (every 100 evals), `aggregate_metrics.csv`, `stats_friedman.csv`, `stats_ranks.csv`.

Friedman tests on HV ratio (`stats_friedman.csv`, metric = hv_ratio; k = 22, N = 30, Nemenyi CD = 6.02):
| feeder, budget | chi2 | p | best (mean rank) | worst (mean rank) |
|---|---|---|---|---|
| 33, 2,000 | 531.7 | 3.4e-99 | NSGA-III/E1R (5.27), median HV 1.0000 | MOEA/D/E2 (20.70), median HV 0.5204 |
| 33, 10,000 | 515.4 | 8.8e-96 | NSGA-III/E1R (4.73), median 1.0000 | MOEA/D/E2 (21.10), median 0.5932 |
| 69, 5,000 | 447.1 | 1.6e-81 | PLS (2.77), median 1.0000 | MOEA/D/E2 (21.30), median 0.3914 |
| 69, 25,000 | 421.3 | 3.5e-76 | PLS (3.72), median 1.0000 | MOEA/D/E2 (21.40), median 0.5506 |

Fraction of exact Pareto points found (`aggregate_metrics.csv`): best variants 33-bus 10k NSGA-III/E1R mean 0.982 (median 1.0, full front in 23/30 runs, `runs_full_front`); 69-bus 25k PLS mean 1.000 (30/30 runs, median evaluations to full front 1,588.5, `evals_to_full_median`); worst MOEA/D/E2: mean 0.018 (33, 10k) and 0.003 (69, 25k), 0/30 runs with full front.

Statistical detail (`stats_ranks.csv`, metric = hv_ratio, Holm-adjusted Wilcoxon vs best):
- 33-bus: no significant difference (Holm p >= 0.05) between the best and the other E1 variants of NSGA-II, SPEA2, SMS-EMOA and NSGA-III at 10k (7 variants), and also AGE-MOEA and PLS at 2k (10 variants); all E2, MOEA/D and random-search variants are significantly worse (Holm p <= 4.2e-5, A12 >= 0.97).
- 69-bus: PLS is significantly better than every other variant at both budgets (all Holm p < 0.05; e.g. vs NSGA-II/E1R at 25k p = 0.034, A12 = 0.58; vs NSGA-II/E2 p = 6.7e-5, A12 = 0.95).

Encodings (median over the 6 MOEAs of per-variant medians, large budget; computed from `aggregate_metrics.csv`): HV ratio E1R 1.000 / E1P 1.000 / E2 0.957 (33) and E1R 1.000 / E1P 0.986 / E2 0.944 (69); mean fraction found E1R 0.964 / E1P 0.919 / E2 0.522 (33) and 0.891 / 0.788 / 0.344 (69). Penalty encoding spends a median of 824 (33) and 3,186 (69) evaluations on infeasible decodes (`infeasible_evals_median`) vs 123 / 74 for repair.

Random search (`aggregate_metrics.csv`, large budget): median HV 0.79-0.89, mean fraction found 0.04-0.17 (33) and 0.015-0.05 (69); no run found the full front.

## 5. Three most striking findings
1. A trivially simple Pareto local search with branch-exchange moves finds the complete exact 69-bus front in 30/30 runs (median 1,588.5 evaluations, i.e. 0.39 % of the 407,924 configurations) and is significantly better than all six MOEAs at both budgets; on 33-bus it is statistically tied with the best MOEAs at 2,000 evaluations.
2. Encoding matters more than the algorithm: with the random-key (Kruskal) encoding no MOEA found the full 33-bus front in any of 180 runs (`runs_full_front` = 0 for all E2 MOEA variants at 10k), whereas with loop encoding + repair NSGA-II, NSGA-III, SPEA2, SMS-EMOA reach it in 17-23 of 30 runs; pymoo's MOEA/D (default settings, no duplicate elimination) is worse (lower median HV ratio) than random search with the same encoding in 5 of 6 feeder/encoding combinations at the large budget.
3. The exact fronts are tiny (13 and 20 points, <= 0.03 % of feasible configurations), the Vmin >= 0.90 constraint is never active on them, and exhaustive ground truth for 33/69-bus costs 8 s / 126 s, about as much as 16 MOEA runs, so for these standard test feeders metaheuristic "Pareto fronts" can and should be checked against exact ones; many MOEA runs stagnate on incomplete archives (e.g. 92 of 450 69-bus 25k runs of NSGA-II/NSGA-III/SPEA2/SMS-EMOA/AGE-MOEA end at exactly the same HV ratio 0.982033).

## 6. Limitations and things that did not work / were not done
- Reliability data are parametric (R0 follows Gautam, Bhusal & Benidris, arXiv:2305.01180: lambda linear in |Z| 0.1-0.4 f/yr, repair 6 h). Per-branch values of Amanulla et al. (2012) could not be accessed; customer numbers and switching time are assumptions. Fault model has no backfeed restoration through tie switches.
- The benchmark covers F2E-U only; F3 and V90 fronts are computed but not used for benchmarking (V90 fronts equal U fronts anyway).
- Metrics are on the unbounded archive of all evaluated solutions, not on final populations. Small-budget results are prefixes of large-budget runs (exactly equivalent, as no algorithm adapts to the budget).
- PLS memoises evaluated configurations; the MOEAs do not (pymoo only removes duplicates within a generation). This favours PLS somewhat; the `n_unique_cfgs` column in `raw_metrics.csv` documents distinct configurations evaluated per run.
- The "evaluations to 99 % HV" medians in `aggregate_metrics.csv` are over the runs that reached it (`evals_to_99hv_nreached` gives that number).
- Step 5 (base-paper style algorithms, BO/MGO) was skipped as allowed.
- AGE-MOEA in pymoo requires numba; it was installed (version in `run_meta.json`).
