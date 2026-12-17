# Run 3 design: computations answering the MAJOR review comments

Status: design plus code, verified in SMOKE mode only. No full run has been made and no run-3 result exists yet.
Every number marked "run 2" or "verified" comes from the files in `results/run2/` or from the smoke run. Smoke numbers only test the pipeline (2 seeds, budgets of a few hundred evaluations) and are not results.

Reviewer comments are written as R<reviewer>#<number of the MAJOR comment>.

## Common rules

- Code lives in `src/run3/` and reuses `src/run2/common2.py` and `src/core.py` by import. No run-2 file is changed.
- Seeds: benchmark seeds 0-29 (same as run 2). Tuning seeds 100-109, disjoint from them. Subset draws in P1 use rng 31. The LHS in P6 uses scipy qmc seed 2027. Bootstraps use seed 0. DupKeyRepair uses rng 20000+seed.
- Resumable checkpoints: each run writes `cache_run3/<part>/<instance>/<alg>_<enc>_<setting>_<cap>_<seed>.npz` (+ `.pkl` rows) and is skipped if present. Each stage writes its CSVs to `results/run3/` and its log to `logs/run3/`.
- SMOKE (`RUN3_SMOKE=1`): seeds {0,1}, tuning seeds {100,101}; budgets 33-bus 200/500, 69-bus 300/800; a reduced variant set; P5 checks the front configurations plus 200 random ones per feeder instead of all; P6 uses 5 LHS draws. Outputs go to `results/run3_smoke/`.
- Gates (the run stops being trusted if one fails):
  - G1: the run-3 code reproduces the run-2 rows exactly (HV to 1e-12, unique and raw counts, found set, population HV).
  - G2: the exact-reference HV recomputed in P1 equals the stored run-2 value.
  - G5: fronts recomputed with NR losses equal the stored fronts.
  - G6: the reliability code reproduces the stored ENS/SAIDI and the run-1 fronts.
- Unique-evaluation budgets as in run 2 (33-bus 2,000/10,000; 69-bus 5,000/25,000), plus low checkpoints 200/500/1,000/2,000 logged from the same runs.
- CPU hours come from `estimate_cost.py`: run-2 CPU per run (17.8 CPU-h for run 2 in all) scaled by the smoke-measured cost of each new variant, on a 4-core machine. The upper bounds assume the slowest observed per-lookup cost.

## P0: pre-check on run-2 files (no new runs)

- Answers: R1#1 (preliminary).
- Verified: the union of all run-2 runs already contains the whole exact front on every instance at both budgets. A reference built from the union of runs is therefore equal to the exact front at the run-2 budgets. 17-19 of 22 variants on the primary instances, and 13-15 of 15 on the others, find the whole front in the union of their own 30 runs.
- Cost: under 0.01 CPU-h.

## P1: pooled-reference test

- Answers: R1#1, R1#2 (low budgets), R2#4.
- Hypothesis H1: algorithm rankings do not depend on having the exact front. They stay the same when HV and IGD+ use a reference built from runs (the usual practice), including weaker references from subsets of runs and lower budgets.
- Runs (P1 bench): the full run-2 benchmark (7 instances, all run-2 variants, seeds 0-29, the run-2 tuned settings, cap x5), re-run with full logs. The logs give the 200/500/1,000/2,000 checkpoints and the final populations (needed by P8) that run 2 did not save.
- References compared (P1A):
  - exact;
  - pooled_all (union of all runs of all variants);
  - pooled_moea (union of MOEA runs only);
  - pooled subsets of k=3 and k=5 random runs per variant (200 draws);
  - each at every checkpoint budget.
- Metrics per (instance, budget, reference): Friedman mean ranks, Kendall tau-b against the exact ranking, best variant, and the number of Holm-corrected Wilcoxon pairwise decisions that flip.
- Pre-declared rule: a cell has "changed" if tau < 0.80, or the best variant changes, or at least one Holm decision flips (computed in `p1_ranking_exact_vs_pooled.csv` and `p1_subset_studies_summary.csv`). H1 holds if no primary cell changes at the run-2 budgets and at most 10 % of all cells change. This overall verdict is read from those files and is not computed by the code. If H1 fails, the paper reports the share of cells that change as the cost of not having an exact reference.
- Cost: 17.8 CPU-h for the bench (same as run 2) plus under 0.5 CPU-h for the analysis.

## P2: mechanism of the E2 deficit

- Answers: R1#4, R2#3, R3#4, R4#3, R5#1.
- Hypothesis H2: E2 is worse than E1R mainly because many different random-key vectors decode to the same tree, so the search re-visits trees (wasted cache hits) and has more genes than the problem has degrees of freedom. Kruskal decoding itself is not the main cause.
- Variants (all with the run-2 tuned settings of the matching E2 MOEA, cap x5):
  - E2D: E2 with tree-level duplicate filtering. An offspring whose decoded tree is already in the cache or the batch is re-mutated, up to 50 times.
  - E2N: keys only on the non-bridge edges, so the genome length matches the real degrees of freedom.
  - E2DN: both.
  - E2M: E2 with mutation probability 1/(number of loop edges), which gives the same expected number of changed loop genes as E1R.
  - E1RD: E1R with the same duplicate filtering, as a control for the filter alone.
- Runs: 6 MOEAs × {E2N, E2DN, E2M, E1RD} × {33-R0, 69-R0} × 30 seeds, plus E2D × 6 MOEAs × the 6 bi-objective instances × 30 seeds. Tier A runs E2D on the primary instances only (`RUN3_P2_SCOPE=primary`). E1R and E2 come from P1.
- Metric: gap closure G = (X − E2)/(E1R − E2) on the large-budget fraction of exact vectors found (HV ratio secondary), per MOEA and instance, in cells where E1R − E2 ≥ 0.02. Newcombe 95 % CIs on full-front rates. For E1RD: its difference from E1R.
- Pre-declared rule (on E2D, written to `p2_decision.csv`; the same thresholds are reported for E2N and E2M as alternative explanations):
  - median G ≥ 0.5 means "supported";
  - 0.2 ≤ G < 0.5 means "partly";
  - G < 0.2 means "not supported", and the word "because" is then removed from the paper.
  - If E1RD differs from E1R by more than 0.02, the filter has a general effect and the attribution to E2 is weakened.
- Cost: about 25.9 CPU-h on the primary instances (upper bound 43.8), plus about 24.0 CPU-h (upper 39.2) for E2D on the 4 other bi-objective instances (Tier B). Smoke measured cost per lookup relative to E2: E2D 9.2, E2DN 8.2, E1RD 1.11, E2N 0.87, E2M 0.94.

## P3: sensitivity to the raw-lookup cap

- Answers: R1#5, R2#5, R3#5, R5#2.
- Verified from run-2 files: the cap is 5 × the large budget, which is 25 × the small one. 2,705 of 2,880 large-budget MOEA runs reached it. On 69-R0 the median unique evaluations of NSGA2/E1R was 24,232.5 of the 25,000 budget. The median for E2 runs ranged from 202.5 to 4,748.5 unique evaluations, so many E2 runs ended on the cap long before the budget.
- Hypothesis H3: the ranking and the E1R > E2 conclusion do not depend on the cap.
- Runs: 69-R0 and 69-R0-F3 × 6 MOEAs × {E1R, E1P, E2} × caps {x20, none} × 30 seeds. x5 comes from P1. RS and PLS do not depend on the cap and are reused.
  - "none" stops a run after 2,500 consecutive raw lookups without a new unique evaluation, or at a safety cap of 50 × the budget, and reports which rule stopped it.
- Metrics: Kendall tau-b of the Friedman ranking against x5; the sign of E1R − E2 per MOEA; the share of runs that reach the budget, the stall rule or the safety cap.
- Pre-declared rule: "cap-robust" if tau ≥ 0.80 for both caps, the sign of E1R − E2 does not flip for any MOEA, and MOEAD-E2 stays the lowest. Otherwise the cap is reported as a co-factor and the paper's claims are given per cap.
- Cost: x20 about 29.7 CPU-h; none about 53.3 CPU-h (upper 74.3) (central estimate; E2 and MOEAD runs without a cap are the largest uncertainty).

## P4: tuning on a held-out instance, equal grids

- Answers: R1#6, R2#6, R3#6, R4#4, R5#4.
- Verified: in run 2 the tuning instance (33-R0) was also a test instance, and MOEA/D had 5 settings against 3 for the others.
- Hypothesis H4: the run-2 conclusions hold when tuning is done on a different feeder and every MOEA gets the same grid.
- Runs:
  - Tuning (P4): the same 8-setting grid for all six MOEAs (pop 50/100 × crossover/mutation eta 15/20 or 5/5 × mutation multiplier 1/3) × {E1R, E2} × seeds 100-109. Two cross-feeder folds: tuned on 33-R1 and tested on the 69-bus instances; tuned on 69-R1 and tested on the 33-bus instances.
  - Selection (fixed before the run): highest mean fraction found at the small budget. Ties are broken by the fraction at the large budget, then HV at the small budget, then grid order.
  - Test (P4T): 7 instances × the tuned variants × 30 seeds.
  - Ablation (P4B, Tier B): settings S1/S2/S3 × accounting (unique evaluations vs raw prefix, taken from the logs) on 33-R0 and 69-R0.
- Metrics: Kendall tau of rankings against P1; the sign of E1R − E2; how much the fraction found changes for each MOEA.
- Pre-declared rule: H4 holds if tau ≥ 0.80 on both primaries and no E1R − E2 sign flips. Otherwise the paper reports the tuned-on-held-out results as primary. The verdict is read from the P4 outputs; the code does not compute it.
- Cost: tuning 10.9 CPU-h, test 14.8 CPU-h, P4B 12.6 CPU-h (Tier B).

## P5: independent power-flow check

- Answers: R2#7, R3#7, R5#3, R1 minor 14, R4 minor 15.
- Second solver: own polar Newton-Raphson (MATPOWER dSbus/dV form), tolerance 1e-11 p.u. on the power mismatch, flat start, at most 50 iterations. Cross-checked against pandapower 3.5.6 (NR, tolerance_mva 1e-10) on a subset. pandapower runs in its own venv (`/opt/venv_pp`) so the main environment is not changed.
- Verified in smoke:
  - Base-case losses: NR = BFS = 202.6771 kW (33-bus) and 224.9917 kW (69-bus).
  - Front configurations agree with BFS to at most 4.8e-8 kW.
  - pandapower agrees within 4.7e-7 kW on converged configurations.
  - On configurations with low voltage, the stored BFS loss (voltage tolerance 1e-10) can differ by up to about 7e-6 kW; NR matches a BFS re-run at 1e-14 there. This is pilot evidence from 300 samples, and gate G5 checks whether it changes any front.
- Runs (full): NR on every radial configuration of both feeders (50,751 and 407,924).
  - Every configuration that did not converge is re-run with NR at nominal load and with BFS at 20,000 iterations.
  - Its loadability limit λ* is found by bisection (14 steps).
  - A configuration is tested for front entry if any solver converges on it.
  - Also: rounding sensitivity of the fronts at 3, 6 and 9 decimals, and the distribution of minimum voltage.
- Tolerances stated: agreement within 1e-6 kW (the rounding unit) for every front configuration.
- Pre-declared rule: the fronts are confirmed if G5 passes (fronts recomputed with NR losses equal the stored fronts) and no configuration that did not converge would enter a front.
  - In smoke, 100 sampled configurations that did not converge with BFS were re-solved. NR converged on 0 (33-bus) and 1 (69-bus), and BFS at 20,000 iterations on 0 and 1. λ* stayed below 1 in all of them, and none would enter a front. Smoke only; the full run covers every such configuration.
- Cost: about 6.1 CPU-h (upper 9.1), calibrated by timing inside the script.

## P6: reliability-parameter sensitivity

- Answers: R2#2, R5#6. Also the back-feed part of R1#3, R2#1 and R4#5.
- Hypothesis H6: the structure of the loss-ENS front (its size, and which configurations are on it) is stable across plausible reliability parameters, so the conclusions do not rest on one parameter set.
- Model: U_i = sw·Λ + Σ_b λ_b (rep − sw) D[b,i]. The new back-feed variant multiplies the downstream term by (1 − Rb), where Rb = 1 when an open branch has exactly one end in the subtree.
- Design:
  - LHS of 200 sets (qmc seed 2027) over: λ_lo in [0.05, 0.20], ratio in [1, 8], α in [0, 1], repair time in [3, 12] h, switching time in [0.25, 2] h, and log10 kW per customer in [log10 2, 3].
  - One-at-a-time scans with 7 levels per parameter.
  - The named sets R0/R1/R2, each with and without back-feed.
  - All configurations of both feeders, front recomputed exactly per set.
- Metrics: front size; Jaccard index of each front against the R0 front; share of R0 front configurations that stay on the front; whether the V ≥ 0.90 limit becomes active.
- Pre-declared rule: "stable" if the median Jaccard index is ≥ 0.5 and the 5th percentile is ≥ 0.2 (read from the P6 per-set outputs; not computed by the code). Otherwise the paper restricts its claims to the named parameter sets and reports the distribution.
- Gate G6 passed in smoke: ENS reproduced to about 6e-11, and all run-1 fronts are identical.
- Cost: about 5.1 CPU-h (upper 7.6). The 69-bus topology cache (about 0.5 GB) is kept in local `/tmp`, because the network mount refused files of that size.

## P7: harder public feeders

- Answers: R1#8, R2#4a, R3#8, R4#2.
- Method: download the MATPOWER case files (raw.githubusercontent.com), merge multiple slack buses, count spanning trees with the matrix-tree theorem, and estimate enumeration time from the measured per-configuration cost.
  - Pre-declared rule: a case is "enumerable" if it has at most 5e7 trees and the estimate is at most 24 h on this machine.
  - Also checks the TPC-84 file names and `pandapower.networks`.
- Verified:
  - MATPOWER case69 has 68 branches and no tie lines. The project's 5 tie lines come from `src/feeders.py`, so their source must be cited separately.
  - case33bw and case33mg: 5 loops, 50,751 trees.
  - case70da (Das; two slacks merged): 8 loops, 383,204,016 trees, about 31 h of evaluation plus 5 h of filtering. Not enumerable under the rule.
  - case118zh: 15 loops, about 4.46e15 trees.
  - case136ma: 21 loops, about 2.27e18 trees.
  - case16ci: 3 loops, 190 trees.
  - Most other distribution cases are radial with no loops.
  - TPC-84 was not found under the 5 file names tried. `pandapower.networks` holds only case33bw among distribution feeders.
- Consequence (proposed text change): no public feeder harder than the 69-bus can be enumerated exactly under the rule. The paper should therefore narrow its claim to "exact on small benchmark feeders". case70da is listed as a possible 36-hour extension that the authors may choose to run, outside the plan.
- Cost: under 0.1 CPU-h.

## P8: final population vs archive

- Answers: R1#7, R3#1, R3#3.
- Uses the P1 logs; no new runs.
- Outcomes reported side by side:
  - fraction of the exact front found, for the archive and for the final population (primary outcome);
  - full-front rate with Wilson CIs;
  - Kaplan-Meier time to a full front;
  - HV and IGD+ (secondary outcomes).
- E1R − E2 is given per MOEA and pooled, with and without MOEAD, with Newcombe CIs and a bootstrap (seed 0).
- Pre-declared rule (applied when reading `p8_encoding_effect.csv`): a conclusion is reported as robust only if it holds for both the archive and the final population. Otherwise both values are shown and the conclusion is qualified.
- Cost: under 0.5 CPU-h.

## MAJOR comments that need no run

- R4#1 (scope), R4#8 (length), R4#7 (declarations, DOI), R4#6 (novelty and search protocol): text changes only.
- The wording "because" and the qualified title: decided by the P2 rule, with no separate run.
- Statistical re-analyses (R3#1-3, R1#7): a GLMM, TOST equivalence, the exact Friedman test for n=6, and a global FWER all use P1 and P8 data. No new runs.
- R5#5 (traceability of the PLS statistics): documentation.
- The RBTS and Kahouli validations need external data that is not in the project folder. They are not done, and the paper should say so.
- Not implemented: an edge-set encoding, integer-native operators, and E1P on all instances. These are listed as limitations.

## Tiers, cost and command

| Tier | Contents | CPU-h | Wall time on 4 cores |
|---|---|---|---|
| A | P0, P1, P1A, P2 (primary instances), P3, P4 tuning + P4T, P5, P6, P7, P8 | about 165 (upper 221) | about 43 h (upper 58 h) |
| B | P2 E2D on the 4 other bi-objective instances, P4B | about 37 (upper 54) | about 10 h (upper 14 h) |
| All | | about 201 (upper 275) | about 53 h (upper 72 h) |

Numbers from `results/run3_smoke/estimate_full_run.csv` (final clean smoke run). Wall time = CPU-h / 3.8 effective cores. For comparison, run 2 took 17.8 CPU-h.

Smoke status: all 11 stages finished with rc=0. G1 PASS (6 of 6 rows identical to run 2 at full budgets). G2 PASS (max difference 1.1e-16). G6 PASS. G5 runs in full mode only. Smoke verdicts in `p2_decision.csv` and `p3_decision.csv` come from 2 seeds at tiny budgets and are not results.

Full run (all tiers):

    cd /mnt/project-files/pareto-dc/ && bash src/run3/run_all.sh 4

Tier A only:

    cd /mnt/project-files/pareto-dc/ && RUN3_P2_SCOPE=primary RUN3_P4B=0 bash src/run3/run_all.sh 4

The run can be stopped and started again; finished runs are skipped. Before starting the full run, time-stamp this design (a git commit or a Zenodo deposit), so it is clear that the decision rules were fixed before the results existed (R1#21).
