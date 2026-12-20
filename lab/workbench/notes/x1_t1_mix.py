# 觀察 O-093：X1 主候選 × T1 的資金比例（每月再平衡），對照 X1 × T2、X1 × 定版（M-481）、定版、X1 單獨
import sys
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd
from data import Base
import engine, full, evalu as E
from rank import RankSim, mix_series
B = Base(); END = '2026-11-13'; NP = 100
s1 = RankSim(engine.load_spec('v41'), B); s2 = RankSim(engine.load_spec('x1'), B); xs = full.FullSim(engine.load_spec('x_dh5'), B)
P1 = [s1.path(p)[0] for p in range(NP)]; P2 = [s2.path(p)[0] for p in range(NP)]; PX = [xs.path(p, 1000, end=END)[0] for p in range(NP)]
CB = [mix_series([P2[i], P1[i]], [0.6, 0.4]) for i in range(NP)]
SG = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021～2024-11': ('2021-01-01', '2024-11-24'), '2024-11-25～2026-11（一致性）': ('2024-11-25', END)}
V = {'X1 單獨': PX, '定版（T2 60＋T1 40）': CB, 'T1 單獨': P1, 'T2 單獨': P2}
for w in (0.3, 0.4, 0.5, 0.6, 0.7):
    V[f'X1 {w:.0%}＋T1 {1 - w:.0%}'] = [mix_series([PX[i], P1[i]], [w, 1 - w]) for i in range(NP)]
for w in (0.5,):
    V[f'X1 {w:.0%}＋T2 {1 - w:.0%}'] = [mix_series([PX[i], P2[i]], [w, 1 - w]) for i in range(NP)]
    V[f'X1 {w:.0%}＋定版 {1 - w:.0%}（M-481）'] = [mix_series([PX[i], CB[i]], [w, 1 - w]) for i in range(NP)]
V['X1 34＋T2 33＋T1 33'] = [mix_series([PX[i], P2[i], P1[i]], [1 / 3, 1 / 3, 1 / 3]) for i in range(NP)]
med = lambda PP, lo, hi: np.nanmedian(np.array([E.met(p.loc[lo:hi]) for p in PP]), axis=0)
out = ['# O-093 X1 主候選 × T1 資金比例（100 路徑中位數、每月第一個交易日再平衡、組合層全部代碼）\n', '格式：年化／回撤／Calmar\n', '| 組合 | ' + ' | '.join(SG) + ' | 全期回撤 2005～2026-11 |', '|' + '---|' * (len(SG) + 2)]
for k, PP in V.items():
    m = {s: med(PP, lo, hi) for s, (lo, hi) in SG.items()}; full_dd = np.nanmedian([E.met(p.loc['2005':END])[1] for p in PP])
    out.append(f'| {k} | ' + ' | '.join(f'{m[s][0]:+.1%}／{m[s][1]:.1%}／{m[s][2]:.2f}' for s in SG) + f' | {full_dd:.1%} |')
# X1 最深 5 段回撤中各組合同期（平均路徑）
xm = E.path_mean(PX).loc[:END]; e = (1 + xm).cumprod()
def dds(e, k=5):
    out_ = []; mask = pd.Series(False, index=e.index)
    for _ in range(k):
        ee = e.where(~mask); dd = ee / ee.cummax() - 1
        if dd.min() > -0.05: break
        tr_ = dd.idxmin(); p = ee.loc[:tr_].idxmax(); rec = e.loc[tr_:][e.loc[tr_:] >= e.loc[p]]; en = rec.index[0] if len(rec) else e.index[-1]
        out_.append((p, tr_, dd.min())); mask.loc[p:en] = True
    return out_
keys = ['X1 單獨', '定版（T2 60＋T1 40）', 'T1 單獨', 'X1 50%＋T1 50%', 'X1 50%＋定版 50%（M-481）', 'X1 50%＋T2 50%']
pm = {k: E.path_mean(V[k]).loc[:END] for k in keys}
out += ['\n## X1 最深 5 段回撤，各組合同期（平均路徑）', '| 期間 | ' + ' | '.join(keys) + ' |', '|' + '---|' * (len(keys) + 1)]
for p, t, dd in dds(e):
    out.append(f'| {p.date()}→{t.date()} | ' + ' | '.join(f'{(1 + pm[k].loc[p:t]).prod() - 1:+.1%}' for k in keys) + ' |')
yr = pd.DataFrame({k: pm[k].groupby(pm[k].index.year).apply(lambda x: (1 + x).prod() - 1) for k in keys})
out += ['\n## 年度（平均路徑）', yr.to_markdown(floatfmt='+.1%')]
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_X1搭T1.md', 'w').write(txt)
