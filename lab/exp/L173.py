# L-173：X＋X1 合併版（主：X1 60%＋X 40%，每月再平衡；參考：50／50、等風險）vs 新基準 small_combo。計 3 個變體。
# 執行：python lab/core/run.py L-173
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, rank, evalu as E
import L171, M263
from L165 import SEEDS, NP, END, SEGS, seg, combine


def main():
    B = Base(); S = L171.XFix(B); trp = pd.Series(B.get('TAIEX_TR_RET'), index=B.dates).loc[:END]
    XP = [S.path(p, ('all', 10, 1.0), 'E1', sb)[0] for sb in SEEDS for p in range(NP)]
    rs = rank.RankSim(engine.load_spec('x1'), B); X1P = []
    for sb in SEEDS: X1P += [p.loc[:END] for p in rs.run(NP, seed_base=sb, end=S.TEND)['paths']]
    mix = rank.MixSim(engine.load_spec('small_combo'), B); BM = []
    for sb in SEEDS: BM += [p.loc[:END] for p in mix.run(NP, seed_base=sb, end=S.TEND)['paths']]
    V = {'主：X1 60%＋X 40%': [rank.mix_series([a, b], [0.6, 0.4]) for a, b in zip(X1P, XP)],
         '參考：X1 50%＋X 50%': [rank.mix_series([a, b], [0.5, 0.5]) for a, b in zip(X1P, XP)],
         '參考：等風險': [combine(b, a, 'er')[0] for a, b in zip(X1P, XP)]}
    wer = np.mean([combine(b, a, 'er')[1] for a, b in zip(X1P, XP)])
    tb = seg(BM, trp); bm = E.path_mean(BM)
    T = {'新基準（X1 60%＋V4.1 40%）': tb, 'X1 單獨': seg(X1P, trp), 'X 單獨（E1）': seg(XP, trp)}
    for k, v in V.items(): T[k] = seg(v, trp)
    L = ['# L-173：X＋X1 合併版 vs 新基準（3 組種子 × 100 路徑中位數、逐路徑配對；到 2024-12-31）\n']
    L.append('| 版本 | ' + ' | '.join(SEGS) + ' |'); L.append('|' + '---|' * (len(SEGS) + 1))
    for k, t in T.items(): L.append(f'| {k} | ' + ' | '.join(f"{t.loc[s,'年化']:+.1%}／{t.loc[s,'回撤']:.1%}／{t.loc[s,'Calmar']:.2f}" for s in SEGS) + ' |')
    L.append(f'\n格式：年化／最大回撤／Calmar。等風險版 X 平均權重 {wer:.0%}。\n')
    L.append('| 版本 | ΔCalmar 2005–15 | 2016–20 | 2021–24 | 2016–24 | P | Δ回撤 2005–15 | 種子方向（2016–20／2021–24） | 判定 |'); L.append('|---|---|---|---|---|---|---|---|---|')
    J = None
    for k, v in V.items():
        t = T[k]; dc = {s: t.loc[s, 'Calmar'] - tb.loc[s, 'Calmar'] for s in SEGS}
        pv = E.boot_p(E.path_mean(v), bm, lo='2016-01-01', hi='2024-12-31'); ddd = t.loc['2005–15', '回撤'] - tb.loc['2005–15', '回撤']; sd = []
        for kx in range(len(SEEDS)):
            sl = slice(kx * NP, (kx + 1) * NP); a, b = seg(v[sl], trp), seg(BM[sl], trp)
            sd.append(''.join('+' if a.loc[s, 'Calmar'] > b.loc[s, 'Calmar'] else '−' for s in ('2016–20', '2021–24')))
        ok = dc['2016–20'] >= 0.15 and dc['2021–24'] >= 0.15 and pv >= 0.8 and ddd >= -0.05
        if J is None: J = '通過（待保留集驗收與獨立複核）' if ok else '不通過'
        L.append(f"| {k} | {dc['2005–15']:+.2f} | {dc['2016–20']:+.2f} | {dc['2021–24']:+.2f} | {dc['2016–24']:+.2f} | {pv:.2f} | {ddd * 100:+.1f}pt | {' '.join(sd)} | {('通過' if ok else '不通過') + ('' if k.startswith('主') else '（參考）')} |")
    mm = E.path_mean(V['主：X1 60%＋X 40%']); x1m, xm = E.path_mean(X1P), E.path_mean(XP)
    D = mm.index.intersection(bm.index)
    L.append(f'\n- 主版本與新基準日報酬相關 {mm.loc[D].corr(bm.loc[D]):.2f}；X 與 X1 相關 {xm.loc[D].corr(x1m.loc[D]):.2f}；V4.1 部分（新基準−X1）略。')
    L.append('\n## 主版本最大的 5 段回撤（路徑平均淨值）\n')
    L.append('| 前高 → 谷底 | 主版本 | 同期 X1 | 同期 X | 同期新基準 |'); L.append('|---|---|---|---|---|')
    for e in sorted(M263.episodes(mm.loc[:END]), key=lambda e: e['depth'])[:5]:
        w = slice(e['peak'], e['trough']); f = lambda s: (1 + s.loc[w].iloc[1:]).prod() - 1
        L.append(f"| {e['peak']:%Y-%m-%d} → {e['trough']:%Y-%m-%d} | {e['depth']:.1%} | {f(x1m):+.1%} | {f(xm):+.1%} | {f(bm):+.1%} |")
    yr = lambda s: s.groupby(s.index.year).apply(lambda x: (1 + x).prod() - 1)
    Y = pd.DataFrame({'新基準': yr(bm), '主 X1 60%＋X 40%': yr(mm), 'X1': yr(x1m), 'X': yr(xm)})
    L.append('\n## 年度報酬（路徑平均）\n'); L.append('| 年 | ' + ' | '.join(Y.columns) + ' |'); L.append('|' + '---|' * (len(Y.columns) + 1))
    for y_, r in Y.iterrows(): L.append(f'| {y_} | ' + ' | '.join(f'{x:+.1%}' for x in r) + ' |')
    t = T['主：X1 60%＋X 40%']
    head = f"主版本{J}（Calmar {t.loc['2005–15','Calmar']:.2f}／{t.loc['2016–20','Calmar']:.2f}／{t.loc['2021–24','Calmar']:.2f} vs 新基準 {tb.loc['2005–15','Calmar']:.2f}／{tb.loc['2016–20','Calmar']:.2f}／{tb.loc['2021–24','Calmar']:.2f}）"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={'X1+X 60/40': mm, '新基準': bm}, n_variants=3)


if __name__ == '__main__':
    print(main()['summary'])
