# L-174：X＋V4.1 合併版（主：X 60%＋V4.1 40%；參考：50／50、等風險）。判斷一相對 X 單獨，判斷二相對新基準。計 3 個變體。
# 執行：python lab/core/run.py L-174
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, rank, evalu as E
import L171, M263
from L165 import SEEDS, NP, END, SEGS, seg, combine

MAIN = '主：X 60%＋V4.1 40%'


def judge(v, ref, refm, trp, tr):
    t = seg(v, trp); dc = {s: t.loc[s, 'Calmar'] - tr.loc[s, 'Calmar'] for s in SEGS}
    pv = E.boot_p(E.path_mean(v), refm, lo='2016-01-01', hi='2024-12-31'); sd = []
    for kx in range(len(SEEDS)):
        sl = slice(kx * NP, (kx + 1) * NP); a, b = seg(v[sl], trp), seg(ref[sl], trp)
        sd.append(''.join('+' if a.loc[s, 'Calmar'] > b.loc[s, 'Calmar'] else '−' for s in ('2016–20', '2021–24')))
    return t, dc, pv, sd


def main():
    B = Base(); S = L171.XFix(B); trp = pd.Series(B.get('TAIEX_TR_RET'), index=B.dates).loc[:END]
    XP = [S.path(p, ('all', 10, 1.0), 'E1', sb)[0] for sb in SEEDS for p in range(NP)]
    VP, X1P, BM = [], [], []
    rv = rank.RankSim(engine.load_spec('v41'), B); r1 = rank.RankSim(engine.load_spec('x1'), B)
    mix = rank.MixSim(engine.load_spec('small_combo'), B)
    for sb in SEEDS:
        VP += [p.loc[:END] for p in rv.run(NP, seed_base=sb, end=S.TEND)['paths']]
        X1P += [p.loc[:END] for p in r1.run(NP, seed_base=sb, end=S.TEND)['paths']]
        BM += [p.loc[:END] for p in mix.run(NP, seed_base=sb, end=S.TEND)['paths']]
    V = {MAIN: [rank.mix_series([a, b], [0.6, 0.4]) for a, b in zip(XP, VP)],
         '參考：X 50%＋V4.1 50%': [rank.mix_series([a, b], [0.5, 0.5]) for a, b in zip(XP, VP)],
         '參考：等風險': [combine(a, b, 'er')[0] for a, b in zip(XP, VP)]}
    wer = np.mean([combine(a, b, 'er')[1] for a, b in zip(XP, VP)])
    tx, tb = seg(XP, trp), seg(BM, trp); xm, bm, vm, x1m = (E.path_mean(z) for z in (XP, BM, VP, X1P))
    T = {'X 單獨（E1）': tx, 'V4.1 單獨': seg(VP, trp), 'X1 單獨': seg(X1P, trp), '新基準（X1 60%＋V4.1 40%）': tb}
    for k, v in V.items(): T[k] = seg(v, trp)
    L = ['# L-174：X＋V4.1 合併版（3 組種子 × 100 路徑中位數、逐路徑配對；到 2024-12-31）\n']
    L.append('| 版本 | ' + ' | '.join(SEGS) + ' |'); L.append('|' + '---|' * (len(SEGS) + 1))
    for k, t in T.items(): L.append(f'| {k} | ' + ' | '.join(f"{t.loc[s,'年化']:+.1%}／{t.loc[s,'回撤']:.1%}／{t.loc[s,'Calmar']:.2f}" for s in SEGS) + ' |')
    L.append(f'\n格式：年化／最大回撤／Calmar。等風險版 X 平均權重 {wer:.0%}。\n')
    J = {}
    for name, ref, refm, tr in (('判斷一（相對 X 單獨）', XP, xm, tx), ('判斷二（相對新基準）', BM, bm, tb)):
        L.append(f'\n## {name}\n'); L.append('| 版本 | ΔCalmar 2005–15 | 2016–20 | 2021–24 | 2016–24 | P | Δ回撤 2005–15／2016–20／2021–24 | 種子方向 | 判定 |'); L.append('|---|---|---|---|---|---|---|---|---|')
        for k, v in V.items():
            t, dc, pv, sd = judge(v, ref, refm, trp, tr); dd = {s: t.loc[s, '回撤'] - tr.loc[s, '回撤'] for s in SEGS}
            if name.startswith('判斷一'):
                ok = all(dd[s] > 0 for s in ('2005–15', '2016–20', '2021–24')) and dc['2016–20'] >= 0.15 and dc['2021–24'] >= 0.15 and pv >= 0.8
            else:
                ok = dc['2016–20'] >= 0.15 and dc['2021–24'] >= 0.15 and pv >= 0.8 and dd['2005–15'] >= -0.05
            if k == MAIN: J[name] = ok
            L.append(f"| {k} | {dc['2005–15']:+.2f} | {dc['2016–20']:+.2f} | {dc['2021–24']:+.2f} | {dc['2016–24']:+.2f} | {pv:.2f} | {dd['2005–15']*100:+.1f}／{dd['2016–20']*100:+.1f}／{dd['2021–24']*100:+.1f}pt | {' '.join(sd)} | {('通過' if ok else '不通過') + ('' if k == MAIN else '（參考）')} |")
    mm = E.path_mean(V[MAIN]); D = xm.index.intersection(vm.index)
    L.append(f'\n- 日報酬相關：X–V4.1 {xm.loc[D].corr(vm.loc[D]):.2f}；X1–V4.1 {x1m.loc[D].corr(vm.loc[D]):.2f}；X–X1 {xm.loc[D].corr(x1m.loc[D]):.2f}；主版本–新基準 {mm.loc[D].corr(bm.loc[D]):.2f}。')
    f = lambda s, w: (1 + s.loc[w].iloc[1:]).prod() - 1
    L.append('\n## X 最大的 6 段回撤：同期各策略報酬（路徑平均淨值）\n')
    L.append('| 前高 → 谷底 | X | V4.1 | 主版本 | X1 | 新基準 |'); L.append('|---|---|---|---|---|---|')
    for e in sorted(M263.episodes(xm.loc[:END]), key=lambda e: e['depth'])[:6]:
        w = slice(e['peak'], e['trough'])
        L.append(f"| {e['peak']:%Y-%m-%d} → {e['trough']:%Y-%m-%d} | {e['depth']:.1%} | {f(vm,w):+.1%} | {f(mm,w):+.1%} | {f(x1m,w):+.1%} | {f(bm,w):+.1%} |")
    L.append('\n## 主版本最大的 5 段回撤\n'); L.append('| 前高 → 谷底 | 主版本 | 同期 X | 同期 V4.1 | 同期新基準 |'); L.append('|---|---|---|---|---|')
    for e in sorted(M263.episodes(mm.loc[:END]), key=lambda e: e['depth'])[:5]:
        w = slice(e['peak'], e['trough'])
        L.append(f"| {e['peak']:%Y-%m-%d} → {e['trough']:%Y-%m-%d} | {e['depth']:.1%} | {f(xm,w):+.1%} | {f(vm,w):+.1%} | {f(bm,w):+.1%} |")
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = pd.DataFrame({'X': yr(xm), 'V4.1': yr(vm), '主 X60＋V40': yr(mm), '新基準': yr(bm)})
    L.append('\n## 年度報酬（路徑平均）\n'); L.append('| 年 | ' + ' | '.join(Y.columns) + ' |'); L.append('|' + '---|' * (len(Y.columns) + 1))
    for y_, r in Y.iterrows(): L.append(f'| {y_} | ' + ' | '.join(f'{x:+.1%}' for x in r) + ' |')
    t = T[MAIN]
    head = (f"判斷一{'通過' if J['判斷一（相對 X 單獨）'] else '不通過'}、判斷二{'通過' if J['判斷二（相對新基準）'] else '不通過'}（主版本 Calmar {t.loc['2005–15','Calmar']:.2f}／{t.loc['2016–20','Calmar']:.2f}／{t.loc['2021–24','Calmar']:.2f}；"
            f"X {tx.loc['2005–15','Calmar']:.2f}／{tx.loc['2016–20','Calmar']:.2f}／{tx.loc['2021–24','Calmar']:.2f}；新基準 {tb.loc['2005–15','Calmar']:.2f}／{tb.loc['2016–20','Calmar']:.2f}／{tb.loc['2021–24','Calmar']:.2f}）")
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={'X60+V40': mm, 'X': xm, '新基準': bm}, n_variants=3)


if __name__ == '__main__':
    print(main()['summary'])
