# 觀察（奇數）：T2 候選的分批進場 vs 一次買進（每月取樣；持有到原第 60 日收盤）
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab'); sys.path.insert(0, '..')
for p in ('kit', 'core', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd, wb, os
from data import Base
import engine
from rank import RankSim
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); um = wb._mask(wb.universe(min_amt_q=0.2)); T = d.T; odd = d.parity == 1
B = Base(); S = RankSim(engine.load_spec('x1'), B)
OA, CA, VALID, LUL = B.get('OA32'), B.get('CA32'), B.get('VALID'), B.get('LUL')
AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100; R4 = np.asarray(wb.f('rev_high', m=3, lookback=24).a, np.float64)
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); c = .0077; rows = []
for t in idx:
    if S.block[t]: continue
    js = np.nonzero(np.isfinite(S.RK[t]) & odd)[0]
    if not len(js): continue
    r4p = pd.Series(R4[t, js], index=js).rank(pct=True)
    for j in js:
        t0 = t + 1
        if t0 + 61 >= T or not VALID[t0, j] or not OA[t0, j] > 0 or LUL[t0, j]: continue
        e = OA[t0, j]; end = CA[t0 + 59, j]; a = AP[t, j]
        if not (np.isfinite(end) and np.isfinite(a)): continue
        rA = end / e - 1 - c; row = dict(t=t, j=j, ap=a, r4=r4p.get(j, np.nan), A=rA)
        for k in (1, 2):
            lim = e * (1 - k * a / 100); w = CA[t0:t0 + 20, j]; hit = np.nonzero(w <= lim)[0]
            if len(hit): r2 = end / w[hit[0]] - 1 - c; f = 1
            else: r2 = np.nan; f = 0
            row[f'f{k}'] = f; row[f'B1_{k}'] = .5 * rA + .5 * (r2 if f else 0.0)
            p20 = CA[t0 + 19, j]; r20 = end / p20 - 1 - c if np.isfinite(p20) else np.nan
            row[f'B2_{k}'] = .5 * rA + .5 * (r2 if f else r20)
        rows.append(row)
D = pd.DataFrame(rows); D['date'] = d.dates[D.t]; D['期'] = np.where(D.date < '2016-01-01', '2005–15', '2016–24')
D['組'] = np.where(D.ap < 3.24, '低中波動', np.where(D.r4 >= .8, '高波動×營收前20%', '高波動×其他'))
V = {'A 一次全買': 'A', 'B1 半＋跌1ATR補（未觸發留現金）': 'B1_1', 'B2 半＋跌1ATR補（未觸發第20日補）': 'B2_1', 'C1 半＋跌2ATR補（未觸發留現金）': 'B1_2', 'C2 半＋跌2ATR補（未觸發第20日補）': 'B2_2'}
def agg(g):
    o = {}
    for nm, col in V.items():
        x = g[col]; o[nm] = f'{x.mean():+.2%}｜左尾 {(x <= -.2).mean():.1%}｜右尾 {(x >= .3).mean():.1%}｜{g[g.期 == "2005–15"][col].mean():+.1%}／{g[g.期 == "2016–24"][col].mean():+.1%}'
    o['1ATR 觸發率'] = f"{g.f1.mean():.0%}"; o['2ATR 觸發率'] = f"{g.f2.mean():.0%}"; o['筆數'] = len(g)
    return pd.Series(o)
out = ['# T2 候選：分批進場 vs 一次全買（奇數、每月取樣、持有到第 60 日收盤；報酬以總資金計、每批扣 0.77%）\n', '格式：平均｜左尾 ≤−20%｜右尾 ≥+30%｜2005–15／2016–24\n',
       pd.concat([agg(D).rename('全體'), D.groupby('組').apply(agg).T], axis=1).to_markdown()]
# 留現金版本的資金利用率差異：B1 平均只投入 (1+f)/2
out.append(f'\n留現金版本平均投入比例：1ATR {(.5 + .5 * D.f1).mean():.0%}、2ATR {(.5 + .5 * D.f2).mean():.0%}；以「實際投入資金」計的報酬：1ATR {(D.B1_1 / (.5 + .5 * D.f1)).mean():+.2%}、2ATR {(D.B1_2 / (.5 + .5 * D.f2)).mean():+.2%}（vs 一次全買 {D.A.mean():+.2%}）')
txt = '\n'.join(out); print(txt); open('out_tld_pool/結果_分批進場.md', 'w').write(txt)
