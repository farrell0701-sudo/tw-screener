# L-185：X 線執行規則 E1 vs E1b（現金不足時等比例縮小、差額補買）。樣本內（滑價 0.15%）與保留集設定（滑價 0.30%）。引擎修正，不計 DSR。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full, evalu as E
from L165 import SEEDS, NP, SEGS, seg

HST, HEND = '2025-01-02', '2026-11-13'


def run(sim, **kw):
    P, X = [], []
    for sb in SEEDS:
        for p in range(NP):
            r, A = sim.path(p, sb, **kw); P.append(r); X.append(A)
    return P, X


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); trp = pd.Series(B.get('TAIEX_TR_RET'), index=d)
    L = ['# L-185：X 線執行規則 E1 vs E1b（3 組種子 × 100 路徑中位數）\n']; flag = []; H = {}
    for nm in ('x', 'x_dh5'):
        R = {}
        for ex in ('E1', 'E1b'):
            S = dict(engine.load_spec(nm), execution=ex); S0 = dict(S, costs=dict(S['costs'], slip=0.0015))
            P, _ = run(full.FullSim(S0, B), end='2024-12-31'); t = seg(P, trp.loc[:'2024-12-31'])
            Ph, _ = run(full.FullSim(S, B), start=HST, end=HEND)
            Mh = np.nanmedian(np.array([E.met(x.loc[HST:HEND])[:3] for x in Ph]), 0)
            R[ex] = (t, Mh)
        L.append(f'\n## {nm}\n'); L.append('| 執行 | ' + ' | '.join(SEGS) + ' | 保留集 2025-01～2026-11（滑價 0.30%） |'); L.append('|' + '---|' * (len(SEGS) + 2))
        for ex, (t, Mh) in R.items():
            L.append(f'| {ex} | ' + ' | '.join(f"{t.loc[s,'年化']:+.1%}／{t.loc[s,'回撤']:.1%}／{t.loc[s,'Calmar']:.2f}" for s in SEGS) + f' | {Mh[0]:+.1%}／{Mh[1]:.1%}／{Mh[2]:.2f} |')
        dc = {s: R['E1b'][0].loc[s, 'Calmar'] - R['E1'][0].loc[s, 'Calmar'] for s in SEGS}; dh = R['E1b'][1][2] - R['E1'][1][2]
        L.append('| E1b − E1（Calmar） | ' + ' | '.join(f'{dc[s]:+.2f}' for s in SEGS) + f' | {dh:+.2f} |')
        if any(abs(v) > 0.15 for v in list(dc.values()) + [dh]): flag.append(nm)
        H[nm] = R
    tr = E.met(trp.loc[HST:HEND])
    jx = H['x']['E1b'][1]; jc = H['x_dh5']['E1b'][1]
    ok = lambda m: m[0] > tr[0] and m[2] >= 0.8 and m[1] >= -0.35
    L.append(f"\n- 保留集加權報酬指數：{tr[0]:+.1%}／{tr[1]:.1%}／{tr[2]:.2f}。以 E1b 重套 L-182 三項判準：X 原版 {'通過' if ok(jx) else '不通過'}；主候選 {'通過' if ok(jc) else '不通過'}。")
    head = ('各段 Calmar 差都 ≤ 0.15' if not flag else f"需回報：{'、'.join(flag)} 有段 Calmar 差 > 0.15") + f"；E1b 下 L-182：X 原版{'通過' if ok(jx) else '不通過'}、主候選{'通過' if ok(jc) else '不通過'}"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
