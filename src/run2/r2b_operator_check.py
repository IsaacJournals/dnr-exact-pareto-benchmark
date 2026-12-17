"""Run 2: operator fairness check. Instantiates every MOEA x encoding exactly as the benchmark does
(frozen tuned setting and the run-1 setting S1), sets it up on 33-R0 and records the variation
operators actually wired into pymoo's mating (sampling, crossover, mutation, repair), population size,
offspring per generation and duplicate elimination. Writes results/run2/operators_check.csv and
operators_check_summary.csv (one row per encoding: are operator types/probabilities identical across
the six MOEAs?)."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common2 as C

def p(x):
    try:
        return float(x.value) if hasattr(x, 'value') else (None if x is None else float(x))
    except Exception:
        return str(x)

I = C.get_inst('33-R0'); ch = pd.read_csv(C.OUT_RES + 'tuning_choice.csv')
st = {(r.alg, r.enc): r.chosen_setting for r in ch.itertuples()}
rows = []
for which in ['S1', 'tuned']:
    for alg in C.MOEAS:
        for enc in C.ENCS:
            setting = 'S1' if which == 'S1' else st[(alg, enc)]
            ev = C.Evaluator(I, C.GRID[setting]['scale'])
            a = C.make_alg(alg, enc, I, ev, 0, setting)
            a.setup(C.DNRProblem(I, enc, ev), termination=C.UniqueTermination(ev, 10, 10 ** 6), seed=0)
            m = a.mating; cx = m.crossover; mu = m.mutation
            dup = type(a.eliminate_duplicates).__name__ if not isinstance(a.eliminate_duplicates, bool) else str(a.eliminate_duplicates)
            rows.append(dict(config=which, alg=alg, enc=enc, setting=setting,
                             sampling=type(a.initialization.sampling).__name__,
                             crossover=type(cx).__name__, crossover_prob=p(cx.prob), crossover_eta=p(cx.eta),
                             crossover_vtype=str(getattr(cx, 'vtype', None)), crossover_repair=type(getattr(cx, 'repair', None)).__name__,
                             mutation=type(mu).__name__, mutation_eta=p(mu.eta),
                             mutation_prob_var=p(mu.prob_var) if mu.prob_var is not None else '1/n (pymoo default min(0.5,1/n))',
                             mutation_repair=type(getattr(mu, 'repair', None)).__name__,
                             algorithm_repair=type(a.repair).__name__, pop_size=a.pop_size,
                             n_offsprings=getattr(a, 'n_offsprings', None), duplicate_elimination=dup,
                             objective_scaling='base-case' if C.GRID[setting]['scale'] else 'none',
                             moead_neighbours=C.GRID[setting]['T'] if alg == 'MOEAD' else None))
df = pd.DataFrame(rows); df.to_csv(C.OUT_RES + 'operators_check.csv', index=False)
S = []
for (which, enc), g in df.groupby(['config', 'enc']):
    cols = ['sampling', 'crossover', 'crossover_prob', 'crossover_vtype', 'crossover_repair', 'mutation', 'mutation_prob_var',
            'mutation_repair', 'pop_size']
    same = {c: g[c].astype(str).nunique() == 1 for c in cols}
    S.append(dict(config=which, enc=enc, identical_operator_types_and_probs=all(same.values()),
                  differing=','.join(c for c, v in same.items() if not v) or '-',
                  eta_settings='|'.join(sorted(set(f'{a}:{c}/{m}' for a, c, m in zip(g.alg, g.crossover_eta, g.mutation_eta)))),
                  dup_elim_on_all_but_moead=bool((g[g.alg != 'MOEAD'].duplicate_elimination != 'NoDuplicateElimination').all()),
                  algorithm_repair='|'.join(sorted(g.algorithm_repair.unique()))))
pd.DataFrame(S).to_csv(C.OUT_RES + 'operators_check_summary.csv', index=False)
print(df.to_string()); print(pd.DataFrame(S).to_string())
