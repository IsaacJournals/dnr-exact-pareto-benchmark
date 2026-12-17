"""Run 3, P7: are there harder public feeders whose exact front is still obtainable? (no invented data)
Downloads MATPOWER distribution cases (raw files of github.com/MATPOWER/matpower, data/ folder) into
<cache>/matpower_dl/, parses only the numeric bus/branch tables (text parsing, nothing executed), merges the
slack bus(es) of type 3 into one root, keeps every branch (in service and normally open), and reports buses,
branches, normally-open branches, cyclomatic number m, the exact number of spanning trees (matrix-tree theorem,
exact integer Bareiss determinant), the number of candidate m-subsets C(n_loop_edges, m) that the run-1 GF(2)
filter would test, and the estimated enumeration + evaluation wall time at the measured 69-bus throughput
(results/enumeration_summary.json). The 84-bus Taiwan Power (TPC) feeder is probed under a few plausible
MATPOWER file names; pandapower's bundled networks are listed if the pandapower venv exists.
Decision rule (pre-declared): a feeder is 'enumerable with the current pipeline' if trees <= 5e7 and the
estimated total wall time <= 24 h on 4 cores; otherwise the claims are restricted to five-loop feeders.
Output: p7_harder_instances.csv, p7_probe_log.csv"""
import os, re, json, math, subprocess, urllib.request
import numpy as np, pandas as pd
import networkx as nx
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # _HERE_PATH (robust import on the network mount)
import common3 as C
core = C.core

BASE = 'https://raw.githubusercontent.com/MATPOWER/matpower/master/data/'
CASES = ['case33bw', 'case69', 'case85', 'case118zh', 'case136ma', 'case141', 'case70da', 'case74ds', 'case94pi',
         'case33mg', 'case28da', 'case22', 'case38si', 'case51ga', 'case51he', 'case12da', 'case15da', 'case15nbr',
         'case16am', 'case16ci', 'case17me', 'case18', 'case18nbr', 'case4_dist']
TPC_PROBES = ['case84', 'case84tpc', 'case83', 'case_TPC84', 'case84ds']
DL = C.CACHE + 'matpower_dl/'

def fetch(name):
    os.makedirs(DL, exist_ok=True); f = DL + name + '.m'
    if os.path.exists(f): return f, 'cached'
    try:
        with urllib.request.urlopen(BASE + name + '.m', timeout=60) as r:
            data = r.read()
        open(f, 'wb').write(data); return f, 'ok'
    except Exception as e:
        return None, repr(e)[:120]

def table(s, name):
    m = re.search(r'mpc\.' + name + r'\s*=\s*\[(.*?)\];', s, re.S)
    rows = []
    for line in m.group(1).split('\n'):
        line = line.split('%')[0].strip().rstrip(';').strip()
        if line: rows.append([float(v) for v in line.split()])
    return np.array(rows)

def analyse(f):
    s = open(f, errors='replace').read()
    bus = table(s, 'bus'); br = table(s, 'branch')
    ids = bus[:, 0].astype(int); slack = set(ids[bus[:, 1] == 3].tolist())
    root = min(slack) if slack else int(ids[0])
    mp = {b: (root if b in slack else b) for b in ids}
    fb = [mp[int(a)] for a in br[:, 0]]; tb = [mp[int(b)] for b in br[:, 1]]
    nodes = sorted(set(mp.values()))
    E = [(a, b) for a, b in zip(fb, tb) if a != b]
    n_open = int((br[:, 10] == 0).sum()) if br.shape[1] > 10 else 0
    G = nx.MultiGraph(); G.add_nodes_from(nodes); G.add_edges_from(E)
    conn = nx.is_connected(G)
    m = len(E) - (len(nodes) - 1) if conn else None
    trees = core.spanning_tree_count([a for a, b in E], [b for a, b in E], nodes) if conn else 0
    bridges = sum(1 for _ in nx.bridges(nx.Graph(G))) if conn else None
    n_loop_edges = len(E) - bridges if conn else None
    cand = math.comb(n_loop_edges, m) if conn else None
    return dict(n_bus=len(bus), n_slack=len(slack), n_branch=len(br), n_normally_open=n_open, connected=conn,
                cyclomatic_m=m, spanning_trees=str(trees), log10_trees=math.log10(trees) if trees else None,
                n_loop_edges=n_loop_edges, candidate_m_subsets=str(cand), log10_candidates=math.log10(cand) if cand else None)

def main():
    es = json.load(open(C.RUN1 + 'enumeration_summary.json'))[1]
    eval_rate = es['n_radial'] / es['t_powerflow_reliability_s']            # configurations per second, 4 processes (69-bus)
    cand_rate = es['n_candidate_subsets'] / es['t_enumerate_s']              # candidate subsets per second (GF(2) filter)
    rows, probe = [], []
    for c in CASES:
        f, st = fetch(c); probe.append(dict(file=c + '.m', status=st))
        if f is None: continue
        try:
            r = analyse(f)
        except Exception as e:
            r = dict(error=repr(e)[:200])
        r['case'] = c
        if r.get('spanning_trees') not in (None, '0') and 'error' not in r:
            tr = float(int(r['spanning_trees'])); cd = float(int(r['candidate_m_subsets']))
            r['est_hours_eval'] = tr / eval_rate / 3600; r['est_hours_candidate_filter'] = cd / cand_rate / 3600
            r['enumerable_current_pipeline'] = bool(tr <= 5e7 and r['est_hours_eval'] + r['est_hours_candidate_filter'] <= 24)
            r['harder_than_69'] = bool(tr > 407924 and (r['cyclomatic_m'] or 0) > 5)
        rows.append(r)
    for c in TPC_PROBES:
        f, st = fetch(c); probe.append(dict(file=c + '.m', status=st))
    py = os.environ.get('RUN3_PP_PYTHON', '/opt/venv_pp/bin/python')
    if os.path.exists(py):
        out = subprocess.run([py, '-I', '-c', "import pandapower.networks as pn; print('|'.join(sorted(n for n in dir(pn) if 'case' in n.lower() or 'cigre' in n.lower() or 'dickert' in n.lower() or 'kerber' in n.lower())))"],
                             capture_output=True, text=True)
        probe.append(dict(file='pandapower.networks', status=out.stdout.strip()[:2000] or out.stderr.strip()[:300]))
    R = pd.DataFrame(rows)
    C.write_csv(R, 'p7_harder_instances.csv'); C.write_csv(pd.DataFrame(probe), 'p7_probe_log.csv')
    print(R.to_string()); print(pd.DataFrame(probe).to_string())

if __name__ == '__main__':
    main()
