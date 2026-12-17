# Do the run-1 conclusions hold under fair accounting?

Run 1: raw evaluations (every look-up counted; only PLS memoised), untuned S1 operators, 33-R0 and 69-R0 only
(`results/RESULTS_SUMMARY.md`, `results/raw_metrics.csv`). Run 2: unique evaluations for all algorithms, equal tuning,
7 instances (`RESULTS_SUMMARY_RUN2.md`). The run-1 vs run-2 differences mix two changes (accounting and tuning).

| run-1 conclusion | run 2 | verdict | evidence |
|---|---|---|---|
| PLS significantly better than all six MOEAs on 69-bus at both budgets; best-ranked (mean rank 2.77 / 3.72) | 69-R0: PLS best-ranked at 5k (6.37), significantly better than 13/18 MOEA variants; at 25k tied at mean rank 7.42 with NSGA-II, NSGA-III, SMS-EMOA, SPEA2 /E1R (all 30/30 full front), better than 7/18 | **Weakened**: PLS keeps an anytime advantage (fewest unique evals to the full front among 30/30 variants: 1,588.5 vs 2,017 for NSGA-II/E1R) but no longer dominates at the large budget | `stats_friedman_run2.csv`, `pls_comparison.csv`, `aggregate_run2.csv` `evals_to_full_median`, `accounting_sensitivity.csv` |
| PLS statistically tied with best MOEAs on 33-bus at 2k | 33-R0: PLS significantly worse than 3/18 (2k) and 9/18 (10k) variants; 9/30 full-front runs vs 30/30 for the best E1 MOEAs | **Reversed on 33-R0**: the min-ENS end point is isolated in the branch-exchange graph (separate front component), PLS finds it only by random restart (0.300 of runs) | `hard_point_attrs.csv`, `hard_points_correlates.csv` |
| PLS across instances | Mean rank over 6 bi-objective instances: 6.25 (large) vs 5.33 for five E1R MOEAs; within the Nemenyi CD | **Not a winner overall** | `across_instance_ranks.csv` |
| Encoding matters more than the algorithm; no E2 MOEA found the full 33-bus front | E1R > E2 in mean fraction found on all 7 instances (e.g. 33-R0 0.985 vs 0.765; 69-R0 0.979 vs 0.818); E2 variants now do find full fronts (33-R0 mean 2.5 of 30 runs per E2 variant, 69-R0 18.7) | **Holds** (direction and size of the completeness gap), the "never" part does not | `encoding_effect.csv` |
| Mechanism of the E2 deficit | Exact decode probabilities of Pareto configurations are 0.49-1.24 x uniform (no strong bias); E2 MOEAs evaluate only ~700-4,100 unique trees before stagnating | New: the deficit is re-proposal of already-seen trees (low unique-evaluation yield), not decoder bias | `decoder_bias_summary.csv`, `encoding_effect.csv` `median_unique_evals` |
| pymoo MOEA/D (default) worse than random search in 5/6 feeder-encoding combinations | After tuning MOEA/D/E1R reaches 30/30 full fronts on 33-R1 and 69-R1, but MOEA/D/E2 is still below RS/E2 on 6/7 instances and last across instances (mean rank 14.5) | **Holds for E2; not for E1R** | `aggregate_run2.csv`, `tuning_summary.csv`, `across_instance_ranks.csv` |
| Many runs stagnate at HV ratio 0.982033 | Explained: always the same 6 of 20 vectors missing (12+13 open group and tie-71 group), 7-21 gene-index steps from the found core; plateau falls from 105 (run 1, 25k) to 19 runs (run 2, 25k) with eta 5 mutation | **Explained** | `plateau_0982033.json`, `plateau_genotype_distances.csv` |
| Exact fronts tiny; Vmin constraint inactive; ground truth cheap | Counts, optima and all 7 fronts reproduced | **Holds** | `checks_ground_truth.csv`, `checks_fronts.csv` |

Rank agreement between runs (Spearman of variant mean ranks): 0.81 / 0.88 (33-R0), 0.59 / 0.76 (69-R0) (`accounting_sensitivity.csv`).
