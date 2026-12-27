# 觀察 O-170 補充（看過第一輪後的查證）：極端月、只用可量月份、用不近高的 SP 補滿、股池波動
from pathlib import Path
s0 = Path(__file__).with_name('sp_near_count.py').read_text(encoding='utf-8'); exec(s0[:s0.index("E1, E2 = M.y <= 2015")]); lo = M.n < 10; q = M[lo]
print('2018-02：', M[M.m == '2018-02'][['n', 'no', 'r', 'u']].to_string(index=False)); print('<10 檔可量月份的奇數檔數：', q.no[q.r.notna()].describe()[['mean', '50%', 'max']].round(1).to_dict())
for n, x in (('<10 檔', q), ('<10 檔 去掉 2018-02', q[q.m != '2018-02']), ('5～9 檔 去掉 2018-02', M[(M.n >= 5) & lo & (M.m != '2018-02')]), ('≥10 檔', M[~lo]), ('≥10 檔 去掉最好一個月', M[~lo].drop(M[~lo].e.idxmax()))): x = x[x.r.notna()]; w = x.no / x.no.sum(); print(f'  {n}（{len(x)} 月）：贏股池 平均 {fm(bs(x.e, x.y))}、中位 {P(x.e.median())}、按檔數加權 {P((x.e * w).sum())}；50 日 平均 {fm(bs(x.e50, x.y))}、中位 {P(x.e50.median())}')
print('  股池月報酬標準差：<10 檔', f'{q.u.std() * 100:.1f}', '、≥10 檔', f'{M.u[~lo].std() * 100:.1f}', '；股池 ≤−10% 的月份：<10 檔', f'{(q.u <= -.1).sum()}／{len(q)}', '、≥10 檔', f'{(M.u[~lo] <= -.1).sum()}／{(~lo).sum()}', '；≥+10%：', f'{(q.u >= .1).sum()}／{len(q)}', '、', f'{(M.u[~lo] >= .1).sum()}／{(~lo).sum()}')
g = q[(q.n == 0) | q.r.notna()].copy(); need = (1 - g.w); g['fill'] = g.cash + need * g.f.fillna(0); st = lambda v: f'平均 {P(v.mean())}、標準差 {v.std() * 100:.1f}、最差月 {P(v.min())}、累乘 {P((1 + v).prod() - 1)}、最深回撤 {P(((1 + v).cumprod() / (1 + v).cumprod().cummax() - 1).min())}'
for nm, x in (('可量＋0 檔月份', g), ('同上去掉 2018-02', g[g.m != '2018-02'])): print(f'{nm}（{len(x)} 月；未扣成本）：\n  每檔 1/10 留現金：{st(x.cash)}\n  買滿（平均分）：{st(x.full)}\n  用不近高的 SP 補滿 10 檔：{st(x.fill)}\n  股池：{st(x.u)}\n  大盤：{st(x.mk)}')
al = M[(M.n == 0) | M.r.notna()].copy(); al['c'] = np.where(al.n < 10, al.cash, al.r); al['b'] = al.full; al['fl'] = np.where(al.n < 10, al.cash + (1 - al.w) * al.f.fillna(0), al.r)
for k, m in (('2007～2012', al.y <= 2012), ('2015～2024', al.y >= 2015)): print(f'全期 {k}（{int(m.sum())} 月，月資料、未扣成本）：留現金 {st(al.c[m])}｜買滿 {st(al.b[m])}｜補滿 {st(al.fl[m])}｜股池 {st(al.u[m])}')
# 更正：上面排除的 7 個月（名單有股票但沒有奇數股）含 2008-06、2008-09 → 放回去。近高那幾檔的報酬未知：留現金版以「該月不近高 SP 的報酬」與「0」各算一次當範圍
print('\n── 51 個月全部放回 ──'); q = M[M.n < 10].copy(); print('放回的月份：' + '、'.join(f'{r.m}（{r.n} 檔、股池 {P(r.u)}）' for _, r in q[(q.n > 0) & q.r.isna()].iterrows())); q['r1'] = q.r.where(q.r.notna(), q.f); A_ = M.copy(); A_['r1'] = A_.r.where(A_.r.notna(), A_.f)
def ver(x, rr): w = x.w.where(x.n < 10, 1.); return pd.DataFrame({'留現金': w * rr.fillna(0), '買滿': np.where(x.n > 0, rr.fillna(0), 0.), '補滿': w * rr.fillna(0) + (1 - w) * x.f.fillna(0), '股池': x.u, '大盤': x.mk}, index=x.index)
for nm, x in (('<10 檔（51 月）', q), ('2007～2012 全部月份', A_[A_.y <= 2012]), ('2015～2024 全部月份', A_[A_.y >= 2015])):
    z = ver(x, x.r1); print(nm); [print(f'  {c}：{st(z[c])}') for c in z]; z0 = ver(x, x.r.fillna(0)); print(f'  （未知月份當 0：留現金 {st(z0["留現金"])}）')
