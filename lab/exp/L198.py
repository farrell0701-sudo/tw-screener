# L-198：T2 排名拿掉 ΔT_ld10（x_rank both → tld）。判準見 registry_L.md L-198。
import sys, copy
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, evalu as E
from rank import RankSim, mix_series

SEEDS = (1000, 2000, 3000); NP = 100
SG = {'2005–15': ('2005-01-01', '2015-12-31'), '2016–20': ('2016-01-01', '2020-12-31'), '2021–26': ('2021-01-01', '2026-11-13')}


def main():
    B = Base(); t2 = engine.load_spec('x1'); t1 = engine.load_spec('v41')
    t2n = copy.deepcopy(t2); t2n['signals']['rules']['x_rank'] = 'tld'
    sims = {'T2': RankSim(t2, B), 'T2只T_ld': RankSim(t2n, B), 'T1': RankSim(t1, B)}
    out = {k: {sb: [s.path(p, seed_base=sb) for p in range(NP)] for sb in SEEDS} for k, s in sims.items()}
    combos = {'基準（定版）': ('T2', 'T1'), 'R1：T2 只用 T_ld': ('T2只T_ld', 'T1')}
    M = {c: {sb: [mix_series([out[a][sb][i][0], out[b][sb][i][0]], [0.6, 0.4]) for i in range(NP)] for sb in SEEDS} for c, (a, b) in combos.items()}
    med = lambda PP, lo, hi: np.nanmedian(np.array([E.met(p.loc[lo:hi]) for p in PP]), axis=0)
    allp = lambda D: [x for sb in SEEDS for x in D[sb]]
    L = ['# L-198：T2 排名拿掉 ΔT_ld10（3 種子 × 100 路徑中位數）\n', '## 合併版（T2 60%＋T1 40%）', '| 版本 | ' + ' | '.join(SG) + ' |', '|' + '---|' * (len(SG) + 1)]
    T_ = {c: {s: med(allp(M[c]), lo, hi) for s, (lo, hi) in SG.items()} for c in M}
    for c in M: L.append(f'| {c} | ' + ' | '.join(f'{T_[c][s][0]:+.1%}／{T_[c][s][1]:.1%}／{T_[c][s][2]:.2f}' for s in SG) + ' |')
    c = 'R1：T2 只用 T_ld'; b = '基準（定版）'
    dC = {s: T_[c][s][2] - T_[b][s][2] for s in SG}; dd = T_[c]['2005–15'][1] - T_[b]['2005–15'][1]
    pv = E.boot_p(E.path_mean(allp(M[c])), E.path_mean(allp(M[b])), lo='2016-01-01', hi='2026-11-13')
    sd = []
    for sb in SEEDS:
        sd.append(''.join('+' if med(M[c][sb], *SG[s])[2] - med(M[b][sb], *SG[s])[2] > 0 else '−' for s in SG))
    can = all(v >= -0.15 for v in dC.values()) and dd >= -0.02 and pv >= 0.5
    imp = all(v >= 0.15 for v in dC.values()) and pv >= 0.8
    verdict = '可拿掉' + ('（且改善）' if imp else '') if can else '不可拿掉'
    L += ['\n格式：年化／回撤／Calmar。\n', '| ΔCalmar 2005–15 | 2016–20 | 2021–26 | Δ回撤 2005–15 | P（2016–26） | 種子方向（三段） | 判定 |', '|---|---|---|---|---|---|---|',
          f"| {dC['2005–15']:+.2f} | {dC['2016–20']:+.2f} | {dC['2021–26']:+.2f} | {dd*100:+.1f}pt | {pv:.2f} | {' '.join(sd)} | {verdict} |"]
    L += ['\n## 子策略單獨', '| 子策略 | ' + ' | '.join(SG) + ' | 交易數 | 平均持有日 | 每筆平均 | 勝率 |', '|' + '---|' * (len(SG) + 5)]
    for k in sims:
        P = [r[0] for sb in SEEDS for r in out[k][sb]]; tr = pd.DataFrame([t for sb in SEEDS for r in out[k][sb] for t in r[1]], columns=['c', 'd0', 'd1', 'w', 'ret', 'hold', 'why', 'st', 'lk'])
        Ts = {s: med(P, lo, hi) for s, (lo, hi) in SG.items()}
        L.append(f'| {k} | ' + ' | '.join(f'{Ts[s][0]:+.1%}／{Ts[s][1]:.1%}／{Ts[s][2]:.2f}' for s in SG) + f' | {len(tr) / (len(SEEDS) * NP):.0f}／路徑 | {tr.hold.mean():.1f} | {tr.ret.mean():+.2%} | {(tr.ret > 0).mean():.0%} |')
    var = 0.26 ** 2 / 252
    m = E.path_mean(allp(M[c])).loc['2005':]; L.append(f'\nDSR R1：全域 N=832 {E.dsr(m, 832, var):.3f}')
    L.insert(1, f'**結論：{verdict}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=f'T2 只用 T_ld：{verdict}', n_variants=1)


if __name__ == '__main__':
    print(main()['summary'])
