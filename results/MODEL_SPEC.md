# Model specification (all assumptions)

## Networks
- IEEE 33-bus: MATPOWER `case33bw.m` (Baran & Wu 1989), 33 buses, 37 branches (5 normally-open ties 33-37), 12.66 kV, Sbase 10 MVA, total load 3715 kW / 2300 kvar.
- IEEE 69-bus: MATPOWER `case69.m` (68 branches) plus the 5 standard tie lines 11-43, 13-21, 15-46, 50-59, 27-65 (branches 69-73; r = x = 0.5, 0.5, 1, 2, 1 ohm) exactly as in the sibling repository (`feeders.py`, copied unmodified).
- 118-bus `case118zh.m` (Zhang et al. 2007) is used only for the matrix-tree count (enumeration infeasible).
- Branch numbering in all outputs is 1-based in MATPOWER file order (ties appended last).

## Power flow
- Constant-power loads, slack voltage 1.0 p.u., backward/forward sweep written in path-matrix form: for a radial configuration with reduced branch-node incidence matrix A, the downstream (path) matrix is D = |inv(A^T)| (D[b,i] = 1 iff bus i is downstream of branch b). Iteration: I_node = conj(S/V); I_branch = D I_node; V = 1 - D^T (z * I_branch). Tolerance max|dV| < 1e-10 p.u., at most 500 iterations.
- Validated against the reference implementation `dnr.pf` of the sibling repository: identical losses (0.0 kW max difference on 3000 configurations) and identical optima.
- Non-convergence: a radial configuration whose sweep does not converge in 500 iterations (or whose voltage magnitude drops below 0.05 p.u.) is flagged `conv = False` and treated as infeasible (no power-flow solution). Check (`results/pf_nonconvergence_check.json`): for 200 randomly sampled non-converged configurations per feeder, 0/200 (33-bus) and 1/200 (69-bus) converged when allowed 5000 iterations, and the largest uniform load scaling at which the sweep converges (bisection, 12 steps) was < 1 for 100 % (33-bus) and 99.5 % (69-bus) of the sample, i.e. essentially all of them lie beyond the voltage-collapse nose point at nominal load; the rare exceptions are at the nose itself, where losses are far above every Pareto-optimal value (see RESULTS_SUMMARY), so they cannot affect the fronts. Independently of the power flow, every non-converged configuration has ENS and SAIDI (all parameter sets R0-R2) larger than the largest ENS/SAIDI on the corresponding exact front (e.g. 33-bus ENS_R0: min over non-converged 59,781 kWh/yr vs front nadir 44,617), so each would be dominated by the minimum-loss Pareto point unless its (non-existent) loss were below the global minimum loss.
- Ploss = sum_b |I_b|^2 r_b (kW); Vmin = minimum bus voltage magnitude (p.u.).

## Enumeration
- A set O of m = |E| - |V| + 1 branches is the open-switch set of a radial (spanning-tree) configuration iff the m x m submatrix B[:,O] of the fundamental-cycle matrix is non-singular over GF(2). All m-subsets of the non-bridge branches (branches lying on at least one fundamental loop) are tested in vectorised form; this is exhaustive by construction (a bridge can never be open in a radial configuration).
- Completeness check: the count equals the matrix-tree-theorem count (exact integer Bareiss determinant of the reduced Laplacian), and 2000 randomly sampled accepted sets were re-checked by union-find.

## Reliability model
Fault model: one feeder breaker at the substation; every branch is switchable (standard DNR assumption); single-contingency, no-overlap. A permanent fault on in-service branch b trips the breaker and interrupts all customers; the fault is isolated by opening the switches of b, customers upstream of b are restored after switching time s, customers downstream of b remain out for the repair time r_b (no alternative supply via ties is modelled, i.e. no backfeed restoration).

U_i = sum_{b in service} lambda_b * (r_b if i downstream of b else s)  (h/yr)
ENS = sum_i L_i U_i (kWh/yr, L_i = bus active load in kW)
SAIDI = sum_i N_i U_i / sum_i N_i (h/customer.yr)
SAIFI = sum_{b in service} lambda_b (interruptions/customer.yr; every customer sees every fault)

Parameter sets (no per-branch failure-rate table for these feeders could be read from a verifiable source, so a transparent parametric model is used; the base set follows a published convention):

| set | lambda_b (f/yr) | r_b (h) | s (h) | customers N_i |
|---|---|---|---|---|
| R0 (base) | linear in |Z_b| from 0.1 (smallest |Z|) to 0.4 (largest |Z|), all branches incl. ties | 6 | 1 | max(1, round(P_i/10 kW)) for load buses, 0 for zero-load buses |
| R1 | uniform 0.25 | 6 | 1 | as R0 |
| R2 | proportional to resistance (length proxy), mean 0.1 over all branches | 5 | 0.5 | 1 per load bus |

R0 source: M. Gautam, N. Bhusal, M. Benidris, "Deep Q-Learning-based Distribution Network Reconfiguration for Reliability Improvement", arXiv:2305.01180 (2023): "failure rate is proportional to branch impedance, largest-impedance branch 0.4 f/yr, smallest 0.1 f/yr, linear interpolation for remaining branches", repair time 6 h for all branches. The switching time s = 1 h and the customer model are our assumptions. Amanulla, Chakrabarti & Singh (2012, IEEE TPWRD 27(2):918-926, doi:10.1109/TPWRD.2011.2179950, verified on Crossref) is the classic reference for loss-reliability DNR on the 33-bus system, but its per-branch data table could not be accessed (paywalled) and is therefore not used.

Note: under R1 SAIFI is identical for all configurations (always n-1 in-service branches with equal lambda); SAIFI is stored but not used as an objective.

## Objective sets and constraints
- F2E = (Ploss, ENS_R0) [primary, used in the MOEA benchmark]; F2S = (Ploss, SAIDI_R0); F3 = (Ploss, ENS_R0, SAIDI_R0); the same with R1 and R2 for sensitivity. All minimised.
- U: feasible = power flow converged; V90: additionally Vmin >= 0.90 p.u.
- Objectives are rounded before dominance testing (loss and ENS to 1e-6, SAIDI to 1e-9) so that floating-point summation-order noise cannot split ties; ties (distinct configurations with identical rounded objective vectors) are reported.

## MOEA benchmark (problem F2E-U)
- Evaluation = table lookup in the exhaustive results; each lookup counts as one objective evaluation, including evaluations of infeasible (non-radial in E1P, or no-power-flow-solution) configurations. Radiality checks inside the repair operator are not objective evaluations; their number is logged (`repair_checks`).
- Encodings: E1R loop-based integer (one gene per fundamental loop selecting its open branch) with Lamarckian repair (re-sample a random gene up to 50 times, then the whole vector, until radial); E1P same encoding with graded penalty F = (1.5 + v) * Fmax, where v = m - rank_GF2(B[:,O]) is the number of independent loops left closed and Fmax is the worst feasible value of each objective; E2 random-key (one real key per branch, decoded by Kruskal's minimum-spanning-tree algorithm, always radial). Radial configurations without a power-flow solution receive F = 1.5 Fmax in all encodings.
- Algorithms (pymoo 0.6.2): NSGA-II, NSGA-III (Das-Dennis 50 reference directions), SPEA2, MOEA/D (50 weight vectors, 20 neighbours, neighbour-mating probability 0.9, pymoo default decomposition), SMS-EMOA, AGE-MOEA; population 50; SBX (p=0.9, eta=15) + polynomial mutation (eta=20, p=1/n) for all (with rounding repair for the integer encodings); duplicate elimination on (pymoo default, not available in MOEA/D). Baselines: random search (RS, uniform genotypes in each encoding), Pareto local search (PLS, Paquete et al. 2004) on the tree directly with branch-exchange moves, random-key random restarts, memoised (never re-evaluates a configuration).
- Budgets: 33-bus 2,000 and 10,000; 69-bus 5,000 and 25,000 evaluations; seeds 0-29. Each run is executed once at the large budget; since none of the algorithms adapts to the budget, the first 2,000/5,000 evaluations are identical to a run stopped there. All metrics use the best-so-far non-dominated archive of all feasible configurations evaluated within the first B evaluations (unbounded archive).
- Metrics, in objectives normalised by the exact front's ideal and nadir points: HV ratio = HV(archive)/HV(exact front), reference point 1.1 in each normalised objective (= nadir + 0.1(nadir - ideal)); IGD+; GD; fraction of exact Pareto-optimal objective vectors found exactly; evaluations to reach HV ratio >= 0.99 and to find the full front (exact, per evaluation).
- Statistics per feeder and budget over the 22 algorithm-encoding variants: Friedman test (blocks = seeds) with mean ranks, Nemenyi critical difference (alpha = 0.05), two-sided Wilcoxon signed-rank vs the best-ranked variant with Holm correction, Vargha-Delaney A12 (best vs other), medians, IQR and percentile bootstrap 95 % CI of the median (10,000 resamples).
