# Run-2 pre-declared analysis protocol

Written before any run-2 tuning or benchmark run was executed (file timestamp precedes
`logs/run2/r2_tune.log` and `logs/run2/r3_bench.log`). Run label: STANDARD_RUN. Code: `src/run2/`
(entry point `src/run2/run_all.sh`); run-1 code and outputs are untouched.

## Problems (instances)
Bi-objective (Ploss, ENS) on two feeders x three reliability parameter sets (`results/MODEL_SPEC.md`):
33-R0, 33-R1, 33-R2, 69-R0, 69-R1, 69-R2 (exact fronts `results/front_{33,69}_F2E[_R1|_R2]_U.csv`).
Tri-objective (Ploss, ENS_R0, SAIDI_R0) on 69-bus R0 (`front_69_F3_U.csv`), reported separately and
not part of the across-instance summary. 33-bus R0 F3 is skipped because its Pareto set is identical to
F2E (run 1, `figures/fig_b_triobjective_front.csv`). Primary instances: 33-R0 and 69-R0.

## Evaluation accounting (primary)
Every algorithm evaluates through a per-run cache. The budget counts UNIQUE evaluations: the first
look-up of a configuration (feasible, or radial without power-flow solution) or, for the penalty
encoding E1P, of a distinct non-radial genotype (infeasible decodes cost one evaluation). Repeats cost 0.
Runs terminate when the unique count reaches the large budget (safety cap: 20 x budget raw look-ups;
runs hitting it are reported). Budgets: 33-bus 2,000 and 10,000; 69-bus 5,000 and 25,000 unique
evaluations; seeds 0-29 for every variant and instance. Run-1 raw-evaluation results are re-used,
not re-run, as a secondary sensitivity analysis.

## Variants
6 MOEAs (pymoo 0.6.2: NSGA-II, NSGA-III, SPEA2, MOEA/D, SMS-EMOA, AGE-MOEA) x 3 encodings (E1R, E1P,
E2), random search (RS) x 3 encodings, PLS: 22 variants per instance. Population 50 (MOEA/D and NSGA-III
on the tri-objective instance: 55 das-dennis directions, H = 9; NSGA-III population stays 50).
Same variation operators for every MOEA within an encoding: E1 (integer loop genes): SBX(p=0.9) + PM
(p = 1/n) on the integer bounds with rounding repair; E2 (random keys in [0,1]): real SBX(p=0.9) + PM.
Duplicate elimination on wherever pymoo offers it (all but MOEA/D).
If compute time is excessive, E1P may be dropped on the four non-primary bi-objective instances; seeds
are never reduced below 30.

## Light tuning (equal for every MOEA)
Tuning instance 33-R0, seeds 100-104 (disjoint from benchmark seeds), unique-evaluation budget 10,000.
Grid: S1 = run-1 setting (raw objectives, SBX eta 15, PM eta 20); S2 = objectives divided by the
base-case (all tie switches open) objective values; S3 = S2 with SBX eta 5 and PM eta 5. MOEA/D also
gets neighbourhood size T = 10 with S2 and S3 (S2T10, S3T10; T = 20 otherwise), as requested.
Selection per algorithm x encoding: highest mean archive HV ratio at 2,000 unique evaluations;
ties broken by mean HV ratio at 10,000, then mean fraction found at 10,000, then grid order.
The chosen setting is frozen for all instances. PLS and RS have no parameters.

## Metrics
In objectives normalised by the exact front's ideal and nadir: HV ratio (reference 1.1 per
objective), IGD+, GD and fraction of distinct exact Pareto objective vectors found (ties: a vector
counts as found if any configuration with that vector was evaluated). Computed on (a) the archive of
all feasible configurations evaluated within the first B unique evaluations and (b) the final
population (last completed generation with <= B unique evaluations; PLS: its archive; RS: last batch
of 50). Unique evaluations to reach HV ratio >= 0.99 and to find the full front.

## Statistics
Primary metric: archive HV ratio at each budget. Primary comparison: per instance and budget, all 22
variants; Friedman test (blocks = seeds), Nemenyi critical difference (alpha = 0.05), two-sided
Wilcoxon signed-rank of the best-ranked variant vs every other with Holm correction (alpha = 0.05),
Vargha-Delaney A12 (best vs other), median, IQR, percentile bootstrap 95 % CI of the median (10,000
resamples, seed 0). Secondary metrics (IGD+, fraction found, GD, population HV) analysed the same way
and reported as descriptive. Across-instance summary over the six bi-objective instances: per
instance and budget level, variants ranked by median archive HV ratio (average ranks for ties), mean
rank over instances, Friedman test with instances as blocks and Nemenyi CD. Specific question:
"does PLS still win under fair accounting?" = is PLS the best-ranked variant, and is it
significantly better (Holm-adjusted p < 0.05) than every MOEA variant, on each instance/budget.

## Amendment A1 (before any tuning or benchmark run; based only on a 14-run timing pilot, seed 0)
The pilot showed that, under unique accounting, converged MOEA populations mostly re-propose
already-evaluated configurations (e.g. NSGA-II/E1R on 33-R0 needed about 19 raw look-ups per new
configuration late in the run; SMS-EMOA/E2 evaluated 547 unique configurations in 200,000 look-ups;
MOEA/D/E2 100). With a 20 x cap, the experiment would need several days on 4 cores. The stagnation
cap is therefore set to 5 x the large budget in raw look-ups (33-bus 50,000; 69-bus 125,000), identical
for every variant. A run that reaches the cap before spending its unique budget is terminated as
stagnated; its metrics at budget B are those of its archive/population at termination (the unspent
unique budget is forfeited), and the number of such runs is reported per variant (`hit_raw_cap`,
`budget_spent`). E1P is dropped on the four non-primary bi-objective instances and on the
tri-objective instance (allowed by the run-2 brief) to keep total compute near 7 h.

## DEVIATIONS (appended 2026-12-16, after the tuning stage and during the benchmark; primary metric, primary comparison and alpha unchanged)
D1. SPEA2 state leak (bug fix). pymoo 0.6.2 builds SPEA2 with a single module-level default
`SPEA2Survival(normalize=True)` object whose `HyperplaneNormalization` (ideal/nadir/extreme points) persists
across algorithm instances in the same worker process. Every SPEA2 run therefore depended on the runs executed
earlier in that process (detected when a 3-objective SPEA2 run crashed on a 2-objective ideal point left over).
Fix: `common2.make_alg` passes a fresh `SPEA2Survival(normalize=True)` per run. All SPEA2 tuning runs (45) were
re-run with the fix (`r2_tune.py --only=SPEA2`, other algorithms' tuning rows kept: they hold no cross-run
state) and all SPEA2 benchmark runs were re-run. The fixed tuning changed SPEA2/E1P from S3 to S1
(`tuning_choice.csv`; pre-fix files kept locally only, not used). Other pymoo survival objects used
(RankAndCrowding, AGEMOEASurvival, LeastHypervolumeContributionSurvival, NSGA-III/MOEA/D internals) were
checked and hold no cross-run state.
D2. The benchmark driver `r3_bench.py` stores each finished run (resumable cache); no methodological change.
D3. Decoder bias (mechanism a): in addition to the pre-specified 200,000-sample estimates, exact decode
probabilities are reported (E2: closed-form integral via the cycle property, validated against Monte Carlo
and brute force; E1R: exact propagation of the repair Markov chain over the full genotype space), because
200,000 samples give on average 0.5 hits per 69-bus configuration.
