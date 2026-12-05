# M-444：對方實盤期間（2025-11-06～2026-11-13）我方策略同期表現。判準見 registry_M.md M-444。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full

LO, HI = '2025-11-06', '2026-11-13'


def m(r):
    r = r.loc[LO:HI]; eq = (1 + r).cumprod(); n = len(r)
    return eq.iloc[-1] - 1, eq.iloc[-1] ** (245 / n) - 1, (eq / eq.cummax() - 1).min(), eq.iloc[-1] / eq.max() - 1, eq.max() - 1


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); rows = []
    for nm in ('x_dh5', 'x'):
        S = dict(engine.load_spec(nm), start='2025-06-01'); sim = full.FullSim(S, B)
        P = [sim.path(p, 1000)[0] for p in range(100)]; rows.append((nm, np.median([m(p) for p in P], axis=0)))
    for nm in ('small_combo', 'x1', 'v41'):
        P = engine.make_sim(nm, B).run(100)['paths']; rows.append((nm, np.median([m(p) for p in P], axis=0)))
    tr = pd.Series(B.get('TAIEX_TR_RET'), index=d); rows.append(('加權報酬指數', np.array(m(tr))))
    L = [f'# M-444：{LO}～{HI} 同期表現（100 路徑中位數）\n', '| 策略 | 累計 | 年化 | 最大回撤 | 期末距高點 | 最高累計 |', '|---|---|---|---|---|---|']
    for nm, v in rows: L.append(f'| {nm} | {v[0]:+.1%} | {v[1]:+.1%} | {v[2]:.1%} | {v[3]:.1%} | {v[4]:+.1%} |')
    return dict(summary='\n'.join(L) + '\n', headline='外部策略同期對照（描述）', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
