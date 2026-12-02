# M-280：甲＝「大跌後重新轉強」（D ≤ −28%）確認集（偶數代碼 2005–15）；乙＝X 內趨勢股 vs 非趨勢股差距（全部代碼 2005–2024，描述）。
# 執行：python lab/core/run.py M-280
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import M272
from M277 import agg
from M279 import features

TH = -0.28


def main():
    C = M272.Ctx(); W, wc = agg(C.B, 'W')
    L = ['# M-280：「大跌後重新轉強」確認；X 內趨勢股 vs 非趨勢股\n']
    # ---------- 甲 ----------
    Ze, _ = M272.collect(C, ~C.odd, 2005, 2015); Ze = features(C, Ze[Ze.g == 'X'].dropna(subset=['e1']).copy(), W, wc)
    Ze = Ze[np.isfinite(Ze.D)]; Ze['deep'] = Ze.D <= TH; Ze['yr'] = Ze.t.dt.year
    L.append('## 甲、確認集（偶數代碼 2005–2015）：D ≤ −28%（收盤距週線前方阻力 28% 以上，但已貼近 50 日高點）\n')
    L.append('| 組 | 筆數 | 1 個月超額平均 | 中位數 | 強勢比例 | 左尾（≤ −15%） | 右尾（≥ +20%） | 3 個月超額 | 6 個月超額 |'); L.append('|---|---|---|---|---|---|---|---|---|')
    rows = {}
    for tn, m in (('趨勢股', Ze.trend), ('非趨勢股', ~Ze.trend), ('全部 X', pd.Series(True, index=Ze.index))):
        for dn, dm in (('D ≤ −28%', Ze.deep), ('其餘', ~Ze.deep)):
            g = Ze[m & dm]; rows[(tn, dn)] = g
            if len(g) == 0: continue
            L.append(f'| {tn}｜{dn} | {len(g)} | {g.e1.mean() * 100:+.2f}pt | {g.e1.median() * 100:+.2f}pt | {(g.e1 > 0).mean():.0%} | {(g.r1 <= -0.15).mean():.1%} | '
                     f'{(g.r1 >= 0.20).mean():.1%} | {g.e3.mean() * 100:+.2f}pt | {g.e6.mean() * 100:+.2f}pt |')
    a, b = rows[('趨勢股', 'D ≤ −28%')], rows[('趨勢股', '其餘')]
    dif = a.e1.mean() - b.e1.mean(); lt = (a.r1 <= -0.15).mean() - (b.r1 <= -0.15).mean(); d3 = a.e3.mean() - b.e3.mean()
    ok = [dif >= 0.02, lt <= 0.01, d3 > 0, len(a) >= 30]
    J1 = '確認集通過' if all(ok) else '確認集失敗（結案）'
    L.append(f'\n- 主假說（趨勢股）：差 {dif * 100:+.2f}pt、左尾差 {lt * 100:+.1f}pt、3 個月差 {d3 * 100:+.2f}pt、筆數 {len(a)}；條件 ' + '／'.join('✓' if x else '✗' for x in ok) + f' → **{J1}**')
    yd = Ze[Ze.deep].groupby('yr').agg(n=('e1', 'size'), m=('e1', 'mean'))
    L.append('- D ≤ −28% 的年份分布（全部 X）：' + '、'.join(f'{y} {int(r.n)} 筆（{r.m * 100:+.1f}pt）' for y, r in yd.iterrows()))
    # ---------- 乙 ----------
    Za, _ = M272.collect(C, np.ones(C.B.N, bool), 2005, 2024); Za = Za[Za.g == 'X'].dropna(subset=['e1']).copy()
    Za['trend'] = [bool(C.pool[C.d.get_loc(t), j]) for t, j in zip(Za.t, Za.j)]; Za['yr'] = Za.t.dt.year
    L.append('\n## 乙、X 內趨勢股（T_ld 池）vs 非趨勢股（全部代碼 2005–2024，描述）\n')
    L.append(f'- X 持股月 {len(Za):,} 筆；趨勢股占 {Za.trend.mean():.0%}\n')
    L.append('| 組 | 筆數 | 1 個月 平均／中位數 | 強勢比例 | 左尾 | 右尾 | 3 個月 | 6 個月 | 12 個月 |'); L.append('|---|---|---|---|---|---|---|---|---|')
    for nm, g in (('趨勢股', Za[Za.trend]), ('非趨勢股', Za[~Za.trend])):
        L.append(f'| {nm} | {len(g):,} | {g.e1.mean() * 100:+.2f}／{g.e1.median() * 100:+.2f}pt | {(g.e1 > 0).mean():.0%} | {(g.r1 <= -0.15).mean():.1%} | {(g.r1 >= 0.20).mean():.1%} | '
                 f'{g.e3.mean() * 100:+.2f}pt | {g.e6.mean() * 100:+.2f}pt | {g.e12.mean() * 100:+.2f}pt |')
    L.append('\n| 分段 | 趨勢股 1 個月 | 非趨勢股 1 個月 | 差 | 趨勢股筆數占比 |'); L.append('|---|---|---|---|---|')
    for nm, m in (('S2 多頭換股月', ~Za.bear), ('S2 空頭換股月', Za.bear), ('2005–15', Za.yr <= 2015), ('2016–24', Za.yr >= 2016)):
        g = Za[m]; x1, x0 = g[g.trend].e1.mean(), g[~g.trend].e1.mean()
        L.append(f'| {nm} | {x1 * 100:+.2f}pt | {x0 * 100:+.2f}pt | {(x1 - x0) * 100:+.2f}pt | {g.trend.mean():.0%} |')
    yy = Za.groupby('yr').apply(lambda g: g[g.trend].e1.mean() - g[~g.trend].e1.mean())
    L.append(f'\n- 逐年（趨勢股 − 非趨勢股，1 個月）：> 0 的年份 {int((yy > 0).sum())}／{yy.notna().sum()}；' + '、'.join(f'{y} {v * 100:+.1f}' for y, v in yy.items()))
    tp = []
    for t, g in Za.groupby('t'):
        tt = C.d.get_loc(t); x = C.pct(C.Tr[tt].astype(np.float64), tt)[g.j.to_numpy()]
        tp.append(pd.Series(x, index=g.index))
    Za['tp'] = pd.concat(tp); Za['tq'] = Za.groupby('t').tp.rank(pct=True)
    q = np.minimum((Za.tq * 5 - 1e-9).astype(int), 4)
    L.append('\n- X 內 T_ld 五分位（1＝最低 … 5＝最高）1 個月超額：' + '、'.join(f'Q{i + 1} {Za[q == i].e1.mean() * 100:+.2f}pt（左尾 {(Za[q == i].r1 <= -0.15).mean():.1%}）' for i in range(5)))
    head = f"甲 {J1}（趨勢股 D ≤ −28% 差 {dif * 100:+.2f}pt、{len(a)} 筆）；乙 趨勢股 {Za[Za.trend].e1.mean() * 100:+.2f}pt vs 非趨勢股 {Za[~Za.trend].e1.mean() * 100:+.2f}pt"
    L.insert(1, f'**結論：{head}**\n')
    return dict(summary='\n'.join(L) + '\n', headline=head, series={}, n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
