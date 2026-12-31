# M-502 查核（不改判定）：2021-10 單月 −14% 是哪幾檔、是真的急漲還是還原價錯誤；拿掉它之後五項還差多少
import os, io, contextlib, textwrap; from pathlib import Path
E = Path(__file__).resolve().parents[2] / 'exp' / 'M502.py'; t_ = E.read_text(encoding='utf-8'); __file__ = str(E); exec(textwrap.dedent(t_[t_.index("    ed = Path"):t_.index("    n15 = ")])); O_ = G['OA_']; ts = G['ts']; sid = G['sid']
for ym in ('2021-10', '2020-11', '2021-03'):
    a = [t for t in ts if str(days[t])[:7] == ym][0]; b = ts[ts.index(a) + 1]; g = D[m & (D.t == a)]
    for r in g.itertuples(): p = price[a + 1:b + 2, r.j]; c = C_[a + 1:b + 2, r.j]; print(ym, sid[r.j], f'名單日 {str(days[a])[:10]}→{str(days[b + 1])[:10]} 還原開盤 {(O_[b + 1, r.j] / O_[a + 1, r.j] - 1) * 100:+.0f}%｜未還原收盤 {p[0]:.1f}→{p[-1]:.1f}（{(p[-1] / p[0] - 1) * 100:+.0f}%）｜還原與未還原每日報酬最大差 {np.nanmax(np.abs((c[1:] / c[:-1]) - (p[1:] / p[:-1]))) * 100:.1f}%｜單日最大漲 {np.nanmax(p[1:] / p[:-1] - 1) * 100:.1f}%｜期貨日量中位 {r.fv:.0f}、一口 {r.lot:.0f} 萬')
q = m & ~((D.t == [t for t in ts if str(days[t])[:7] == '2021-10'][0])); Lq = legs(q)
for mn in ('X1', '組合'): G['main'] = XD[mn].to_numpy(); r, c_, k, mc, mo, d_ = cmp(Lq, W, .003); print(f'{mn} 拿掉 2021-10：夏普差 {d_[0]:+.2f}（{d_[1]:+.2f}／{d_[2]:+.2f}）、回撤差 {md(r) - md(c_):+.1f}、追繳 {mc}、單月最大虧損 {mo.min() * 100:.1f}%')
big = D.G3 & (D.fv >= 10); big &= D.t.isin(nz.index); LB = legs(big)
for mn in ('X1', '組合'): G['main'] = XD[mn].to_numpy(); r, c_, k, mc, mo, d_ = cmp(LB, W, .003); print(f'{mn} 同月份、一口金額不限（{big.groupby(D.t).sum()[nz.index].mean():.0f} 檔、成本 0.30%）：夏普差 {d_[0]:+.2f}（{d_[1]:+.2f}／{d_[2]:+.2f}）、回撤差 {md(r) - md(c_):+.1f}、追繳 {mc}、單月最大虧損 {mo.min() * 100:.1f}%')
z = D[m].groupby('t').r20.apply(lambda v: v.max()); print(f'小契約版持股單檔 20 日漲 ≥30%：{(D.r20[m] >= .3).mean():.1%}、≥50%：{(D.r20[m] >= .5).mean():.1%}；一口 >15 萬：{(D.r20[big & ~m] >= .3).mean():.1%}、{(D.r20[big & ~m] >= .5).mean():.1%}')
y = D[m].assign(yr=dt[D.t[m]].year).groupby(['yr', 't']).size().groupby('yr').mean(); print('每年平均檔數：' + '、'.join(f'{a}:{b:.1f}' for a, b in y.items()))
