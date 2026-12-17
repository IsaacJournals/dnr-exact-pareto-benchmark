"""Write results/run_meta.json (versions, hardware, seeds, timings)."""
import os, sys, json, platform, importlib
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
vers = {}
for m in ['numpy', 'scipy', 'pandas', 'pyarrow', 'networkx', 'matplotlib', 'pymoo', 'numba']:
    try: vers[m] = importlib.import_module(m).__version__
    except Exception as e: vers[m] = f'unavailable ({e})'
cpu = [l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')]
mem = [l for l in open('/proc/meminfo') if l.startswith('MemTotal')][0].split()[1]
meta = dict(python=sys.version, platform=platform.platform(), packages=vers,
            hardware=dict(cpu_model=cpu[0] if cpu else '', n_logical_cpus=os.cpu_count(), mem_total_kB=int(mem), gpu=None),
            seeds=list(range(30)), population=50,
            budgets={'33': [2000, 10000], '69': [5000, 25000]},
            enumeration=json.load(open(os.path.join(RES, 'enumeration_summary.json'))))
raw = os.path.join(RES, 'raw_metrics.csv')
if os.path.exists(raw):
    r = pd.read_csv(raw); r = r[r.budget_level == 'large']
    meta['benchmark'] = dict(n_runs=int(len(r)),
        total_cpu_s=float(r.cpu_s_full_run.sum()), total_wall_s_summed=float(r.wall_s_full_run.sum()),
        median_wall_s_per_run_by_feeder=r.groupby('feeder').wall_s_full_run.median().to_dict())
log = os.path.join(ROOT, 'logs', 's3_benchmark.log')
if os.path.exists(log):
    tot = [l for l in open(log) if l.startswith('total')]
    if tot: meta['benchmark_elapsed_wall_s_4proc'] = float(tot[-1].split()[1])
json.dump(meta, open(os.path.join(RES, 'run_meta.json'), 'w'), indent=1, default=str)
print(json.dumps(meta, indent=1, default=str)[:1500])
