# M-413：X 主候選 1／1.5／2／2.5 倍槓桿（每換股日重設、融資利率 6.5%、維持率 130% 追繳）。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from L165 import SEEDS, NP

LEV = [1.0, 1.5, 2.0, 2.5]; RATE = 0.065 / 252


def lever(r, reb, L):
    E = 1.0; A = L; D = L - 1; eq = np.empty(len(r)); calls = 0; lev = L
    for k, x in enumerate(r):
        if reb[k]: A = lev * E; D = (lev - 1) * E
        A *= 1 + x; D *= 1 + RATE; E = A - D
        if D > 0 and A / D < 1.3: calls += 1; D = 0.0; A = E          # 強制賣出、本期改無槓桿（簡化：賣在收盤）
        eq[k] = max(E, 1e-9)
        if E <= 0: eq[k:] = 1e-9; break
    return eq, calls


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates)
    S = engine.load_spec('x_dh5'); sim = full.FullSim(S, B)
    P = [sim.path(p, sb, end='2024-12-31')[0] for sb in SEEDS for p in range(NP)]
    rd = set(d[i + 1] for i in sim.rd if i + 1 < len(d))
    L = ['# M-413：X 主候選槓桿（3 組種子 × 100 路徑，滑價 0.30%，2005-01～2024-12；融資利率 6.5%、維持率 130%）\n',
         '| 槓桿 | 年化（中位數） | 回撤 中位數／最差 5%／最差 | 追繳 中位數次數／至少一次 | 最長水下期 中位數／最差（年） | 2008 年報酬（中位數） |', '|' + '---|' * 6]
    for Lv in LEV:
        cg, md, calls, uw, y08 = [], [], [], [], []
        for r in P:
            r = r.loc['2005-01-01':]; reb = np.array([x in rd for x in r.index])
            eq, c = lever(r.to_numpy(), reb, Lv); e = pd.Series(eq, index=r.index)
            cg.append(e.iloc[-1] ** (252 / len(e)) - 1); dd = e / e.cummax() - 1; md.append(dd.min()); calls.append(c)
            under = (dd < 0).astype(int); grp = (under.diff() != 0).cumsum(); uw.append(under.groupby(grp).sum().max() / 252)
            y08.append(e.loc['2008-12-31':].iloc[0] / e.loc[:'2007-12-31'].iloc[-1] - 1)
        md = np.array(md); calls = np.array(calls)
        L.append(f'| {Lv:.1f} 倍 | {np.median(cg):+.1%} | {np.median(md):.1%}／{np.percentile(md, 5):.1%}／{md.min():.1%} | {np.median(calls):.0f}／{(calls > 0).mean():.0%} | {np.median(uw):.1f}／{max(uw):.1f} | {np.median(y08):+.1%} |')
    return dict(summary='\n'.join(L) + '\n', headline='槓桿回撤與追繳', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
