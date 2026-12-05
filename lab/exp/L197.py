# L-197：T2／T1 改用「停損 10%＋漲 15% 後回落 10%＋跌破 MA60」出場。判準見 registry_L.md L-197。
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
NEW = [{'kind': 'stop_pct', 'pct': 0.10, 'why': '停損10%'}, {'kind': 'trail_after', 'act': 0.15, 'back': 0.10, 'why': '漲15%後回落10%'}, {'kind': 'below_ma', 'n': 60, 'why': '跌破MA60'}]


def main():
    B = Base(); t2 = engine.load_spec('x1'); t1 = engine.load_spec('v41')
    t2n = copy.deepcopy(t2); t2n['exits'] = NEW
    t1n = copy.deepcopy(t1); t1n['exits'] = [e for e in t1['exits'] if e['kind'] in ('market_flag', 'bear_stop')] + NEW
    sims = {'T2': RankSim(t2, B), 'T2新': RankSim(t2n, B), 'T1': RankSim(t1, B), 'T1新': RankSim(t1n, B)}
    out = {k: {sb: [s.path(p, seed_base=sb) for p in range(NP)] for sb in SEEDS} for k, s in sims.items()}
    combos = {'基準（定版）': ('T2', 'T1'), 'A：T2 換': ('T2新', 'T1'), 'B：T1 換': ('T2', 'T1新'), 'C：兩者都換': ('T2新', 'T1新')}
    M = {c: {sb: [mix_series([out[a][sb][i][0], out[b][sb][i][0]], [0.6, 0.4]) for i in range(NP)] for sb in SEEDS} for c, (a, b) in combos.items()}
    med = lambda PP, lo, hi: np.nanmedian(np.array([E.met(p.loc[lo:hi]) for p in PP]), axis=0)
    allp = lambda D: [x for sb in SEEDS for x in D[sb]]
    L = ['# L-197：T 系列改用新出場（3 種子 × 100 路徑中位數）\n', '## 合併版（T2 60%＋T1 40%）', '| 版本 | ' + ' | '.join(SG) + ' |', '|' + '---|' * (len(SG) + 1)]
    T_ = {c: {s: med(allp(M[c]), lo, hi) for s, (lo, hi) in SG.items()} for c in M}
    for c in M: L.append(f'| {c} | ' + ' | '.join(f'{T_[c][s][0]:+.1%}／{T_[c][s][1]:.1%}／{T_[c][s][2]:.2f}' for s in SG) + ' |')
    L += ['\n格式：年化／回撤／Calmar。\n', '| 版本 | ΔCalmar 2016–20 | 2021–26 | P（2016–26） | Δ回撤 2005–15 | 種子方向（16–20／21–26） | 判定 |', '|---|---|---|---|---|---|---|']
    verdict = {}
    for c in ('A：T2 換', 'B：T1 換', 'C：兩者都換'):
        d1 = T_[c]['2016–20'][2] - T_['基準（定版）']['2016–20'][2]; d2 = T_[c]['2021–26'][2] - T_['基準（定版）']['2021–26'][2]
        dd = T_[c]['2005–15'][1] - T_['基準（定版）']['2005–15'][1]
        pv = E.boot_p(E.path_mean(allp(M[c])), E.path_mean(allp(M['基準（定版）'])), lo='2016-01-01', hi='2026-11-13')
        sd = []
        for sb in SEEDS:
            a1 = med(M[c][sb], *SG['2016–20'])[2] - med(M['基準（定版）'][sb], *SG['2016–20'])[2]; a2 = med(M[c][sb], *SG['2021–26'])[2] - med(M['基準（定版）'][sb], *SG['2021–26'])[2]
            sd.append(('+' if a1 > 0 else '−') + ('+' if a2 > 0 else '−'))
        ok = d1 >= 0.15 and d2 >= 0.15 and pv >= 0.8 and dd >= -0.05 and len(set(sd)) == 1; verdict[c] = ok
        L.append(f'| {c} | {d1:+.2f} | {d2:+.2f} | {pv:.2f} | {dd*100:+.1f}pt | {" ".join(sd)} | {"通過" if ok else "不通過"} |')
    L += ['\n## 子策略單獨', '| 子策略 | ' + ' | '.join(SG) + ' | 平均持有日 | 每筆平均 | 勝率 | 平均持股比例 |', '|' + '---|' * (len(SG) + 5)]
    for k in sims:
        P = [r[0] for sb in SEEDS for r in out[k][sb]]; tr = pd.DataFrame([t for sb in SEEDS for r in out[k][sb] for t in r[1]], columns=['c', 'd0', 'd1', 'w', 'ret', 'hold', 'why', 'st', 'lk'])
        ex = pd.concat([r[2] for r in out[k][1000]], axis=1).mean(axis=1).mean()
        Ts = {s: med(P, lo, hi) for s, (lo, hi) in SG.items()}
        L.append(f'| {k} | ' + ' | '.join(f'{Ts[s][0]:+.1%}／{Ts[s][1]:.1%}／{Ts[s][2]:.2f}' for s in SG) + f' | {tr.hold.mean():.1f} | {tr.ret.mean():+.2%} | {(tr.ret > 0).mean():.0%} | {ex:.0%} |')
        if k.endswith('新'): L.append('　出場原因：' + '、'.join(f'{w} {v:.0%}' for w, v in tr.why.value_counts(normalize=True).items()))
    var = 0.26 ** 2 / 252
    for c in ('A：T2 換', 'B：T1 換', 'C：兩者都換'):
        m = E.path_mean(allp(M[c])).loc['2005':]; L.append(f'\nDSR {c}：全域 N=831 {E.dsr(m, 831, var):.3f}')
    head = '；'.join(f"{c[:1]} {'通過' if v else '不通過'}" for c, v in verdict.items())
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=f'T 系列新出場：{head}', n_variants=3)


if __name__ == '__main__':
    print(main()['summary'])
