# 觀察 O-220 第四段（診斷，不改判定）：夏普變好，多少來自「選到弱股」、多少來自「空的東西和 X1＋SP 比較像」
#   同樣 0.5 倍名目、同樣成本：空股池平均、空成交額前 1/3 平均、空 SP 反面（W2）、空台指期；另看各自和 X1＋SP 的日相關與自己的報酬
#   ⑥每檔成本：換成融券（只有換掉的 48% 付成本，賣 0.385%＋買 0.085%＋兩邊滑價 0.30%＋借券費 0.08%）約每月 0.41%，與股票期貨每月 0.30%（全轉倉）相近，不另跑
from pathlib import Path
SRC = Path(__file__).with_name('weak_stocks_short_c.py').read_text(encoding='utf-8'); exec(SRC[:SRC.index('W3, W2 = ')])
W2 = Q.G3 & (Q.am > 2 / 3); base = xs.to_numpy(); ms = {'空股池平均': Q.al, '空成交額前 1/3 平均': Q.am > 2 / 3, '空 SP 反面（全部）': Q.G3, '空 SP 反面（成交額前 1/3）': W2}
for k, y0, y1_ in (('全', 2007, 2024), ('07–15', 2007, 2015), ('16–24', 2016, 2024)):
    print(f'{k}（夏普／回撤／年化｜被空的那籃自己年化｜和 X1＋SP 日相關）')
    for nm, m in ms.items():
        r, on, e, *_x, ok = A_(m); p_ = ok & (days.year >= y0) & (days.year <= y1_); x = ((base + .5 * (-r - e * .003)) / 1.2)[p_]; print(f'  {nm}：{sh(x):.2f}／{md(x):.1f}%／{an(x):+.1f}%｜{an(r[p_]):+.1f}%｜{np.corrcoef(r[p_], base[p_])[0, 1]:.2f}')
    x = ((base + .5 * (-mkd - e * .0004)) / 1.2)[p_]; print(f'  空台指期：{sh(x):.2f}／{md(x):.1f}%／{an(x):+.1f}%｜{an(mkd[p_]):+.1f}%｜{np.corrcoef(mkd[p_], base[p_])[0, 1]:.2f}'); x = (base / 1.2)[p_]; print(f'  放現金：{sh(x):.2f}／{md(x):.1f}%／{an(x):+.1f}%')
r2, on, e2, *_x, ok = A_(W2); rp, on, ep, *_x, _ = A_(Q.al); z = pd.Series(-r2 + rp, days)[ok]; print('W2 與股池平均的差：年化', f'{z.mean() * 24400:+.1f}%、夏普 {sh(z):.2f}')
print('W2 名目 0.2／0.3／0.5 倍：', '｜'.join(f'{w}：{sh(((base + w * (-r2 - e2 * .003)) / 1.2)[ok]):.2f}／{md(((base + w * (-r2 - e2 * .003)) / 1.2)[ok]):.1f}%' for w in (.2, .3, .5)), '｜放現金', f'{sh((base / 1.2)[ok]):.2f}／{md((base / 1.2)[ok]):.1f}%')
T5 = Q[W2].groupby('t').r20.mean(); print('W2 單月最慘（弱股整籃 20 日大漲）：', '、'.join(f'{str(dt[t])[:7]} {v * 100:+.0f}%' for t, v in T5.nlargest(5).items())); big = Q[W2].r20; print(f'單檔 20 日漲 ≥30%：{(big >= .3).mean():.1%}、≥50%：{(big >= .5).mean():.1%}；股池同範圍 {(Q[Q.am > 2 / 3].r20 >= .3).mean():.1%}、{(Q[Q.am > 2 / 3].r20 >= .5).mean():.1%}')
