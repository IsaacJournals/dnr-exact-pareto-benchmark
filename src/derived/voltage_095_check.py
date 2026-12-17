"""Voltage-limit scope check (review round 1, 2026-12-17). Counts, from the saved objective tables
results/configs_{33,69}.parquet (no new power flow), the radial configurations with a power-flow solution
whose minimum voltage reaches 0.95 p.u., and the max Vmin over all configurations.
Writes results/derived_manuscript/voltage_095_check.csv. Run from the project root."""
import pandas as pd
rows = []
for f in ['33', '69']:
    d = pd.read_parquet(f'results/configs_{f}.parquet'); d = d[d.conv]
    rows.append(dict(feeder=f, n_feasible_U=len(d), n_vmin_ge_090=int((d.vmin >= 0.90).sum()),
                     n_vmin_ge_095=int((d.vmin >= 0.95).sum()), max_vmin=d.vmin.max()))
D = pd.DataFrame(rows); D.to_csv('results/derived_manuscript/voltage_095_check.csv', index=False); print(D)
