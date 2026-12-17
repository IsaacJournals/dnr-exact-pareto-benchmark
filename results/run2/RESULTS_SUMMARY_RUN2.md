# Run-2 results summary (STANDARD_RUN)

Every number is copied from the run-2 file and column named next to it (all files in `results/run2/` unless stated).
Protocol: `PROTOCOL.md` (incl. amendment A1 and the appended DEVIATIONS D1-D3). Entry point: `src/run2/run_all.sh`.
Gates: `GATES_RUN2.md` (10/10 PASS). Versions/seeds/checksums: `run_meta.json`.

## 0. What run 2 changes
- Unique-evaluation accounting for every algorithm (per-run cache; repeats cost 0; infeasible E1P decodes cost 1; termination by unique count, stagnation cap 5 x budget raw look-ups, amendment A1).
- Same operators per encoding for all MOEAs (`operators_check_summary.csv`, `identical_operator_types_and_probs` = True for every encoding), population 50, duplicate elimination on (all but MOEA/D, which has none in pymoo).
- Equal light tuning on 33-R0, seeds 100-104 (`tuning_summary.csv`, `tuning_choice.csv`): grid S1 (run-1 setting), S2 (base-case objective scaling), S3 (S2 + SBX/PM eta 5); MOEA/D also S2T10, S3T10 (neighbourhood 10 vs 20), i.e. 5 settings for MOEA/D, 3 for the others. Chosen: S3 for 16 of 18 algorithm-encoding pairs; S1 for AGE-MOEA/E1R and SPEA2/E1P; MOEA/D chose T = 20 (S3) for all encodings (`chosen_setting`).
- 7 instances (33/69 x R0/R1/R2 bi-objective + 69-R0-F3 tri-objective), 30 seeds each; E1P only on 33-R0 and 69-R0 (amendment A1). 3,570 runs (`run_meta.json` `n_benchmark_runs`).
- Bug found and fixed during run 2 (DEVIATION D1): pymoo's SPEA2 default survival object is shared across runs in a process; all SPEA2 tuning and benchmark runs were re-run with a fresh object per run.

## 1. Ground truth re-verified (`checks_ground_truth.csv`, `checks_fronts.csv`)
Radial configurations 50,751 (33) / 407,924 (69) = matrix-tree counts (`run2`); min loss 139.551347 kW (33) / 99.618941 kW (69, 4 tied optima) reproduced by re-running the power flow; all 7 exact fronts recomputed identical to run 1 (`identical_to_run1`): sizes 13, 5, 16, 20, 42 vectors (292 configurations), 12, 28 (`n_front_vectors`).

## 2. Stagnation under unique accounting
2,705 of 2,880 MOEA runs hit the raw-evaluation cap before spending the unique budget (`aggregate_run2.csv`, large budget, sum of `runs_hit_raw_cap` / `n_runs` over the six MOEAs). Median unique configurations actually evaluated at the large budget, e.g. 69-R0: NSGA-II/E1R 24,232.5, NSGA-II/E2 3,239.5, MOEA/D/E2 674.5 (`unique_evals_median`). E2 populations re-propose already-seen trees: median unique evaluations of the E2 MOEAs 699.5-4,139.75 per instance (`encoding_effect.csv` `median_unique_evals`).

## 3. Per-instance results, archive HV ratio (`stats_friedman_run2.csv` metric = hv_ratio; `aggregate_run2.csv`)
All Friedman p <= 1.2e-53 (`friedman_p`). Best = lowest mean rank (`best_variant`; ties listed in `variants_tied_at_best_rank`).

| instance, budget | best (mean rank) | median HV / mean frac. found / full-front runs of best | tied at best rank | PLS median HV / mean frac. / full runs |
|---|---|---|---|---|
| 33-R0, 2k | NSGA-II/E1P (5.50) | 1.0000 / 0.982 / 23 | - | 0.998988 / 0.938 / 6 |
| 33-R0, 10k | NSGA-II/E1P (5.57) | 1.0000 / 1.000 / 30 | 7 E1R/E1P variants of NSGA-II, NSGA-III, SMS-EMOA, SPEA2 | 0.998988 / 0.946 / 9 |
| 33-R1, 2k and 10k | AGE-MOEA/E1R (6.22) | 1.0000 / 1.000 / 30 | 9 variants incl. PLS | 1.0000 / 1.000 / 30 |
| 33-R2, 2k | PLS (4.25) | 1.0000 / 1.000 / 30 | - | same |
| 33-R2, 10k | NSGA-II/E1R (4.87) | 1.0000 / 1.000 / 30 | 5 incl. PLS | 1.0000 / 1.000 / 30 |
| 69-R0, 5k | PLS (6.37) | 1.0000 / 1.000 / 30 | - | same |
| 69-R0, 25k | NSGA-II/E1R (7.42) | 1.0000 / 1.000 / 30 | NSGA-II, NSGA-III, SMS-EMOA, SPEA2 /E1R and PLS | 1.0000 / 1.000 / 30 |
| 69-R1, 5k | AGE-MOEA/E1R (5.93) | 1.0000 / 1.000 / 30 | 6 (no PLS) | 1.0000 / 0.995 / 24 |
| 69-R1, 25k | AGE-MOEA/E1R (6.13) | 1.0000 / 1.000 / 30 | 9 incl. PLS | 1.0000 / 1.000 / 30 |
| 69-R2, 5k | PLS (5.65) | 1.0000 / 1.000 / 30 | PLS, SPEA2/E1R, SPEA2/E2 | same |
| 69-R2, 25k | AGE-MOEA/E1R (5.98) | 1.0000 / 1.000 / 30 | 7 incl. PLS | 1.0000 / 1.000 / 30 |
| 69-R0-F3, 5k | PLS (4.78) | 1.0000 / 1.000 / 30 | - | same |
| 69-R0-F3, 25k | NSGA-II/E1R (5.27) | 1.0000 / 1.000 / 30 | 5 incl. PLS | 1.0000 / 1.000 / 30 |

Fraction found and full-front runs: `aggregate_run2.csv` `frac_found_mean`, `runs_full_front`. Number of variants not significantly worse than the best (Holm, alpha 0.05): `n_variants_not_sig_worse_holm` (6-12 per cell). Unique evaluations to the full front, 69-R0 large: PLS median 1,588.5 (30/30), NSGA-II/E1R 2,017 (30/30), SPEA2/E2 1,491 (29/30) (`evals_to_full_median`, `evals_to_full_nreached`); to HV ratio 0.99: PLS 889, NSGA-II/E1R 1,003 (`evals_to_99hv_median`).
Final-population metrics are in `aggregate_run2.csv` (`pop_hv_median`, `pop_frac_found_mean`) and `stats_ranks_run2.csv` (metric = pop_hv_ratio, pop_frac_found); with an unbounded front of <= 42 vectors and population 50 they are close to the archive values for the elitist MOEAs (e.g. 69-R0 NSGA-II/E1R `pop_frac_found_mean` 1.000) but not for MOEA/D (69-R0 MOEA/D/E1R archive 0.923 vs population 0.723).

## 4. Does PLS still win? (`pls_comparison.csv`)
PLS vs the 12-18 MOEA variants per cell (Holm-adjusted Wilcoxon, `pls_significantly_better`/`_worse`): significantly better than 13/18 (69-R0, 5k), 7/18 (69-R0, 25k), 7/12 and 6/12 (33-R2), 5/12 and 4/12 (69-R0-F3), 2-3/12 elsewhere; significantly worse than 3/18 (33-R0, 2k) and 9/18 (33-R0, 10k: AGE-MOEA, NSGA-II, NSGA-III, SMS-EMOA with E1R and E1P, SPEA2/E1R; e.g. vs NSGA-II/E1R `holm_p` 7.8e-5, `A12_pls_vs_other` 0.15) and never worse on the other instances. PLS is the unique best-ranked variant only at the small budget of 33-R2, 69-R0, 69-R2 (tied) and 69-R0-F3; at every large budget it is tied with the E1R MOEAs at median 1.0 (69-R0: 30/30 full front for PLS and for NSGA-II, NSGA-III, SMS-EMOA, SPEA2 /E1R). Answer: no longer a clear win; on 69-R0 PLS needs the fewest unique evaluations to the full front among the variants that reach it in 30/30 runs but loses on 33-R0, where it finds the min-ENS point in only 30 % of runs (section 7).
Across the six bi-objective instances (`across_instance_ranks.csv`, `across_instance_friedman.csv`; 15 common variants, Friedman p = 1.1e-9 small / 1.6e-9 large, Nemenyi CD = 8.76): large budget, NSGA-II, NSGA-III, SPEA2, SMS-EMOA, AGE-MOEA /E1R share mean rank 5.33, PLS and SPEA2/E2 6.25; small budget NSGA-II/E1R and SPEA2/E1R 4.92, PLS 5.92. Only RS/E1R and MOEA/D/E2 (large) and RS/E1R, RS/E2 (small) are outside the CD of the best (`within_cd_of_best`).

## 5. Encoding effect (`encoding_effect.csv`, large budget, six MOEAs)
Mean fraction of exact vectors found E1R vs E2: 33-R0 0.985 vs 0.765 (E1P 0.975); 33-R1 1.000 vs 0.871; 33-R2 0.990 vs 0.797; 69-R0 0.979 vs 0.818 (E1P 0.928); 69-R1 1.000 vs 0.850; 69-R2 0.999 vs 0.799; 69-R0-F3 0.979 vs 0.805 (`mean_frac_found`). Mean full-front runs per variant E1R 24.0-30.0 vs E2 2.5-22.2 (`mean_runs_full_front`). Medians of the variant median HV ratios are >= 0.9977 for every encoding and instance (`median_of_variant_median_hv`): the encoding effect is in completeness (points found), hardly in HV.

## 6. MOEA/D after tuning (`aggregate_run2.csv`, large budget)
Tuning raised MOEA/D/E1P on 33-R0 from mean HV 0.579 (S1) to 0.999 (S3) (`tuning_summary.csv` `hv_2000_mean`). With E1R, MOEA/D reaches the full front in 30/30 (33-R1, 69-R1), 29/30 (69-R2), 18/30 (33-R2), 15/30 (69-R0), 0/30 (33-R0) runs (`runs_full_front`). With E2 it stays the worst MOEA: median HV 0.709-0.897, mean fraction found 0.18-0.37, and below random search with E2 on 6 of 7 instances (e.g. 69-R0 0.836 vs RS/E2 0.871; the exception 69-R2 0.737 vs 0.722) (`hv_median`). MOEA/D/E2 evaluates only 202.5-935 unique configurations (`unique_evals_median`). Across instances it ranks last at the large budget (14.5, `across_instance_ranks.csv`).

## 7. Mechanisms
(a) Decoder bias (`decoder_bias_summary.csv`, `decoder_bias_front.csv`; exact probabilities, D3). E2 (Kruskal) probability of a Pareto configuration relative to uniform 1/N: 33-bus 0.68-1.24 (median 0.68), 69-bus 0.49-1.11 (median 0.55) (`front_min_ratio`, `front_median_ratio`, `front_max_ratio`); total front mass 0.88 x (33) and 0.59 x (69) uniform (`front_mass_ratio_exact_to_uniform`). E1R (repair): 0.35-0.84 (33), 0.31-0.74 (69); front mass 0.57 x and 0.41 x uniform. So both decoders under-sample Pareto configurations mildly (factor <= 3), no Pareto configuration is unreachable (all E1 genotype multiplicities >= 1); decoder bias does not explain the large E2 deficit, which comes from re-proposal of already-seen trees (section 2). Validation: exact E2 vs 2M Monte Carlo, 17/19 within 95 % CI (`mc_2M_within_95ci_of_exact`); brute force on K4 (development check, not stored).
(b) Hard points (`hard_point_attrs.csv`, `hard_points_find_rates.csv`, `hard_points_correlates.csv`). 33-R0: the min-ENS end point (vec 12, 176.47 kW, open {12,16,27,33,35}) is the only front point at branch-exchange distance >= 2 from all other front points and forms its own front component (`min_exch_dist_other_front_vector` = 2, `front_component_size_vectors` = 1, `n_front_components` = 2); found by PLS in 0.300, E1R MOEAs 0.800, E2 MOEAs 0.128 of runs (`min_find_rate`). 69-R0: find rates of E1R MOEAs correlate with the number of neighbours the point dominates (Spearman 0.747, p = 1.6e-4) and the number of front neighbours (0.576); hardest point vec 17 (129.75 kW).
(c) The run-1 plateau HV ratio 0.982033 (`plateau_0982033.json`, `plateau_genotype_distances.csv`): 203 run-1 69-bus runs sit at it (98 at 5k, 105 at 25k), all with 14 of 20 vectors found (`run1_plateau_runs_n_found`). Deterministic re-runs of one plateau run per MOEA with the unchanged run-1 code (`run1_plateau_reruns`) and all 49 run-2 plateau runs (`run2_plateau`) miss exactly the same six vectors {1, 3, 12, 17, 18, 19}: the three with both branches 12 and 13 open (99.95, 100.97, 116.62 kW) and the three with tie 71 open (129.75, 131.57, 134.42 kW, including the min-ENS end point). In the loop encoding these points lie 7-8 (12/13 group) and 18-21 (tie-71 group) gene-index steps from the nearest found point (`l1_index_distance_to_found`; Hamming 1-3), whereas every found point is 1 index step from another found point; polynomial mutation with eta 20 (run 1) almost never makes such jumps, so populations converge on the connected 14-point core. Run 2 (eta 5) reduces the plateau to 19 of 660 runs at 25k (30 at 5k) (AGE-MOEA/E1R with eta 20: 5, SPEA2/E1P with eta 20: 10, MOEA/D 4) (`n_runs_by_variant_large`).

## 8. Accounting sensitivity (`accounting_sensitivity.csv`, `accounting_sensitivity_ranks.csv`)
Spearman correlation of variant mean ranks run 1 (raw evaluations, S1) vs run 2 (unique, tuned): 0.81 / 0.88 (33-R0 2k/10k), 0.59 / 0.76 (69-R0 5k/25k) (`spearman_mean_rank_run1_vs_run2`). PLS mean rank 2.77 -> 6.37 (69-R0, 5k), 3.72 -> 7.42 (25k), 7.28 -> 11.30 (33-R0, 10k) (`pls_rank_run1`, `pls_rank_run2`). Run-1 vs run-2 differences combine the accounting change and tuning.

## 9. Figures (`figures/run2/`, each PDF + 300-dpi PNG + CSV, regenerated from CSV and pixel-identical: `figure_regeneration_check.csv`)
`fig_r2_hv_box_small|large` (HV box plots per instance), `fig_r2_anytime` (median/IQR archive HV vs unique evaluations), `fig_r2_fraction_found_heatmap`, `fig_r2_decoder_bias`, `fig_r2_hard_points`, `fig_r2_mean_ranks` (mean rank across instances with Nemenyi CD).

## 10. Limitations
E1P only on the two primary instances; MOEA/D got 5 tuning settings vs 3 for the others; most MOEA runs stagnate before spending the unique budget (their unspent budget is forfeited, per amendment A1); tuning used only 5 seeds on 33-R0 and many settings tie at HV 1.0; ties at median HV 1.0 make "best variant" labels arbitrary among the tied set (listed in `variants_tied_at_best_rank`); exact decoder probabilities are for uniform sampling only, not for the offspring distribution of a running MOEA.
