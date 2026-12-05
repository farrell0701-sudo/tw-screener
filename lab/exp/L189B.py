# L-189B：V0（X＋0.2 倍多空點空單）保留集驗收（2024-11-25～2026-11-13，只跑一次）。判準見 registry_L.md L-189B。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from L155 import bull_line
from L189 import ma_state, weekly, positions, COST, W, SEEDS, NP

LO, HI = pd.Timestamp('2024-11-25'), pd.Timestamp('2026-11-13')
XDD = [('2024-11-25', '2025-04-09'), ('2026-03-19', '2026-03-31'), ('2026-06-18', '2026-11-06')]


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); hh = d[(d >= LO) & (d <= HI)]
    tr = B.P['index']['TAIEX_TR'].reindex(d).ffill(); px = B.P['index']['TAIEX_P'].reindex(d).ffill(); trr = tr.pct_change()
    bear = bull_line(px.to_numpy(), d); mast = ma_state(tr); rsi, wr = weekly(tr, d)
    raw, _, _ = positions(0, bear, mast, rsi, wr); pos = pd.Series(raw, index=d).shift(1).fillna(0.0)
    r = (pos * trr - pos.diff().abs().fillna(0) * COST).reindex(hh).fillna(0.0)
    sim = full.FullSim(engine.load_spec('x_dh5'), B)
    L = [f'# L-189B：V0 保留集驗收（{hh[0].date()}～{hh[-1].date()}；3 種子 × {NP} 路徑中位數；只跑一次）\n',
         '| 種子 | X 年化／回撤／Calmar | 疊加 年化／回撤／Calmar | ① 回撤淺 ≥ 2 點 | ② Calmar ≥ X − 0.15 |', '|---|---|---|---|---|']
    ok = []
    for sb in SEEDS:
        P = [p.reindex(hh).fillna(0.0) for p in sim.run(NP, seed_base=sb, end=str(HI.date()))['paths']]
        mx = np.array([E.met(p) for p in P]); mo = np.array([E.met(p + W * r) for p in P])
        x = np.nanmedian(mx, axis=0); o = np.nanmedian(mo, axis=0)
        c1 = o[1] - x[1] >= 0.02; c2 = o[2] >= x[2] - 0.15; ok.append((c1, c2))
        L.append(f'| {sb} | {x[0]:+.1%}／{x[1]:.1%}／{x[2]:.2f} | {o[0]:+.1%}／{o[1]:.1%}／{o[2]:.2f} | {o[1] - x[1]:+.1%} {"✓" if c1 else "✗"} | {o[2] - x[2]:+.2f} {"✓" if c2 else "✗"} |')
    passed = all(a and b for a, b in ok)
    on = pos.reindex(hh) != 0; grp = (on != on.shift()).cumsum()[on]
    segs = [(1 + r[g.index]).prod() - 1 for _, g in grp.groupby(grp)]
    L += [f'\n**驗收：{"通過" if passed else "不通過"}**（①②③ 全過才通過；③＝3 種子一致）',
          f'\n空單（0.2 倍前為 1 倍口徑）本段：報酬 {(1 + r).prod() - 1:+.1%}、放空時間 {on.mean():.0%}、空單段數 {len(segs)}、虧損段比例 {np.mean(np.array(segs) < 0):.0%}；大盤報酬指數本段 {(1 + trr.reindex(hh)).prod() - 1:+.1%}',
          'X 回檔期間（M-426 時期，截在本段內）空單報酬（1 倍口徑）：' + '；'.join(f'{a}→{b} {(1 + r.loc[a:b].iloc[1:]).prod() - 1:+.1%}（大盤 {(1 + trr.loc[a:b].iloc[1:]).prod() - 1:+.1%}）' for a, b in XDD)]
    return dict(summary='\n'.join(L) + '\n', headline=f"L-189B 保留集驗收{'通過' if passed else '不通過'}", n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
