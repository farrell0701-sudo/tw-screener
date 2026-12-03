# L-172：以 E1 引擎（L-171，修正漲跌停鎖死）重算 L-165 第二關：新基準 small_combo ＋ X（等風險主版本；固定 10%／20% 另報）。不計 DSR。
# 執行：python lab/core/run.py L-172
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, rank, evalu as E
import L171
from L165 import SEEDS, NP, END, SEGS, seg, combine


def main():
    B = Base(); S = L171.XFix(B); trp = pd.Series(B.get('TAIEX_TR_RET'), index=B.dates).loc[:END]
    XS = {em: [S.path(p, ('all', 10, 1.0), em, sb)[0] for sb in SEEDS for p in range(NP)] for em in ('E1', 'E0')}
    mix = rank.MixSim(engine.load_spec('small_combo'), B); BM = []
    for sb in SEEDS: BM += [p.loc[:END] for p in mix.run(NP, seed_base=sb, end=S.TEND)['paths']]
    tb = seg(BM, trp); bm = E.path_mean(BM)
    L = ['# L-172：以 E1 引擎重算 L-165 第二關（新基準＋X；3 組種子 × 100 路徑、逐路徑配對；到 2024-12-31）\n']
    L.append('| 組合 | 引擎 | ' + ' | '.join(SEGS) + ' | X 平均權重 | P（2016–24） | 判定 |'); L.append('|' + '---|' * (len(SEGS) + 5))
    L.append('| 新基準 | — | ' + ' | '.join(f"{tb.loc[s,'年化']:+.1%}／{tb.loc[s,'回撤']:.1%}／{tb.loc[s,'Calmar']:.2f}" for s in SEGS) + ' | | | |')
    res = {}
    for em in ('E1', 'E0'):
        for mode, nm in (('er', '等風險（主）'), (0.10, '固定 10%'), (0.20, '固定 20%')):
            C = [combine(s_, b_, mode) for s_, b_ in zip(XS[em], BM)]; cm = [c for c, _ in C]; w = np.mean([x for _, x in C])
            tc = seg(cm, trp); pv = E.boot_p(E.path_mean(cm), bm, lo='2016-01-01', hi='2024-12-31')
            ok = tc.loc['2016–20', 'Calmar'] > tb.loc['2016–20', 'Calmar'] and tc.loc['2021–24', 'Calmar'] > tb.loc['2021–24', 'Calmar'] and pv >= 0.8 \
                and tc.loc['2005–15', '回撤'] - tb.loc['2005–15', '回撤'] >= -0.05
            res[(em, nm)] = (tc, pv, ok)
            L.append(f'| ＋X {nm} | {em} | ' + ' | '.join(f"{tc.loc[s,'年化']:+.1%}／{tc.loc[s,'回撤']:.1%}／{tc.loc[s,'Calmar']:.2f}" for s in SEGS)
                     + f' | {w:.0%} | {pv:.2f} | {"通過" if ok else "不通過"}{"" if nm == "等風險（主）" else "（參考）"} |')
    L.append('\n格式：年化／最大回撤／Calmar（路徑中位數）。判準只適用主版本（等風險）；固定權重為參考。\n')
    xm = E.path_mean(XS['E1']); D = xm.index.intersection(bm.index); xm, b2 = xm.loc[D], bm.loc[D]
    mb, mx = (1 + b2).resample('ME').prod() - 1, (1 + xm).resample('ME').prod() - 1; worst = mb <= mb.quantile(0.1)
    eqb = (1 + b2).cumprod(); ddb = eqb / eqb.cummax() - 1
    L.append('## 分散檢查（E1）\n')
    L.append(f'- 日報酬相關 {xm.corr(b2):.2f}；新基準回撤 > 5% 期間 {xm[ddb < -0.05].corr(b2[ddb < -0.05]):.2f}')
    L.append(f'- 新基準最差 10% 月份（{int(worst.sum())} 個月）：新基準平均 {mb[worst].mean():+.1%}、X 平均 {mx[worst].mean():+.1%}')
    tc, pv, ok = res[('E1', '等風險（主）')]
    head = (f"E1 主版本{'通過' if ok else '不通過'}（Calmar 2016–20 {tc.loc['2016–20','Calmar']:.2f} vs 新基準 {tb.loc['2016–20','Calmar']:.2f}、"
            f"2021–24 {tc.loc['2021–24','Calmar']:.2f} vs {tb.loc['2021–24','Calmar']:.2f}、P {pv:.2f}）")
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
