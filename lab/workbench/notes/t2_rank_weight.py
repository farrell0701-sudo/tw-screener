# 觀察（觀察期）：T2 排名權重 T_ld vs ΔT_ld10（tld＝只用 T_ld、both＝各半（定版）、dtld＝只用 ΔT_ld、random＝對照）
# 只看奇數代碼的逐筆交易（組合由全市場產生，不報組合層績效）；進場 2005-01～2024-08
import sys, io, contextlib, json; from pathlib import Path
import numpy as np, pandas as pd
LAB = Path('/home/claude/tw-screener/lab')
sys.path[:0] = [str(LAB / 'workbench')] + [str(LAB / p) for p in ('kit', 'core', 'exp', 'data')]
import wb
from data import Base
import engine
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N; C = d.C
R1 = np.full((T, N), np.nan); R1[1:] = C[1:] / C[:-1] - 1
up = np.sqrt(pd.DataFrame(np.where(R1 > 0, R1 ** 2, np.where(np.isfinite(R1), 0, np.nan))).rolling(20, min_periods=16).mean().to_numpy())
dn = np.sqrt(pd.DataFrame(np.where(R1 < 0, R1 ** 2, np.where(np.isfinite(R1), 0, np.nan))).rolling(20, min_periods=16).mean().to_numpy())
DR = (up - dn) / (up + dn); r20 = np.asarray(wb.f('ret', n=20).a, np.float64); TL = np.asarray(wb.f('tld').a, np.float64)
dTL = TL - np.vstack([np.full((10, N), np.nan), TL[:-10]])
B = Base(); ti = pd.Series(np.arange(T), index=d.dates)
from panel import load as _ld
S2J = {}
for j, c in enumerate(d.sid): S2J.setdefault(c, []).append(j)
for j, c in enumerate(_ld(['C'])['meta']['security_key'].astype(str)): S2J.setdefault(c, []).insert(0, j)
out = []
for xr in ('both', 'tld', 'dtld', 'random'):
    cp = LAB / f'cache/t2w_{xr}.pkl'
    if cp.exists(): out.append(pd.read_pickle(cp)); continue
    S = engine.load_spec('x1'); S['signals']['rules']['x_rank'] = xr
    tr = pd.DataFrame([t for x in engine.make_sim(S, B).run(20)['trades'] for t in x], columns=['code', 'd0', 'd1', 'w', 'ret', 'hold', 'why', 'st', 'lk'])
    tr['j'] = [next((j for j in S2J[c] if d.valid[ti[t0], j]), S2J[c][0]) for c, t0 in zip(tr.code, tr.d0)]
    tr = tr.groupby(['d0', 'j'], as_index=False).agg(ret=('ret', 'mean'), hold=('hold', 'mean'))
    tr = tr[(tr.d0 >= '2005-01-01') & (tr.d0 <= '2024-08-15') & (d.parity[tr.j] == 1)].copy()
    s = ti[tr.d0].to_numpy() - 1
    tr['差比'] = DR[s, tr.j]; tr['r20'] = r20[s, tr.j]; tr['tld'] = TL[s, tr.j]; tr['dtld'] = dTL[s, tr.j]; tr['xr'] = xr; tr.to_pickle(cp); out.append(tr)
    print(xr, len(tr), flush=True)
D = pd.concat(out); D.to_pickle(LAB / 'cache/t2_rank_weight.pkl')
