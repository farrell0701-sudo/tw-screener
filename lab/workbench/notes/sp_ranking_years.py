# M-498 登記前覆盤（只看奇數）：使用者加的標準「8 成年度要贏」在奇數過不過、有多嚴。不看偶數。
# 三項合成＝月線威廉、單月年增、毛利率增幅 同月百分位平均（缺值 0.5）；前 10 名；50 日；同月相減 → 年平均 → 贏的年度比例
from pathlib import Path
s0 = Path(__file__).with_name('sp_ranking.py').read_text(encoding='utf-8'); exec(s0[:s0.index("for nm, D in (('SP 全部'")]); D = prep(Q)
D['c3'] = (p_(D, 'F1').fillna(.5) + p_(D, 'F2').fillna(.5) + p_(D, 'F4').fillna(.5)) / 3
top = lambda c, h=50: pd.Series({t: q.dropna(subset=[f'e{h}']).nlargest(10, c)[f'e{h}'].mean() for t, q in D.groupby('t') if q[f'e{h}'].notna().sum() > 12})
allm_ = lambda h=50: D.groupby('t')[f'e{h}'].mean(); near = lambda h=50, mn=3: D[D.near].dropna(subset=[f'e{h}']).groupby('t')[f'e{h}'].agg(['mean', 'size']).query(f'size>={mn}')['mean']
def yr(v): v = v.dropna(); g = v.groupby(yo(v)); m = g.mean(); return m, g.size()
def rep(n, v): v = v.dropna(); m, k = yr(v); print(f'{n}：{fm(bs(v, yo(v)))}；贏 {(m > 0).sum()}／{len(m)} 年（{(m > 0).mean():.0%}）｜早 {(m[m.index <= 2015] > 0).sum()}／{(m.index <= 2015).sum()}、晚 {(m[m.index > 2015] > 0).sum()}／{(m.index > 2015).sum()}｜月勝率 {(v > 0).mean():.0%}\n    ' + '、'.join(f'{y}:{P(x)}({k[y]}月)' for y, x in m.items())); return v, m
R = {}
for c, n in (('c3', '三項合成'), ('comb', '四項合成'), ('F4', '只用威廉'), ('dh', '離高')):
    print(f'== {n} 前 10（50 日）'); R[c, 1] = rep('  第一關 − SP 平均', top(c) - allm_()); R[c, 2] = rep('  第二關 − SP＋離高 ≤5% 整組（≥3 檔的月份）', top(c) - near())
print('離高 ≤5% 不足 3 檔的月份：', int((D[D.near].groupby('t').size().reindex(D.t.unique()).fillna(0) < 3).sum()), '／', D.t.nunique())
print('== 對照：已確認的 SP＋離高 ≤5% 自己贏 SP 平均'); rep('  ', near() - allm_())
print('== 隨機挑 10 檔時，贏 SP 平均的年度比例分布'); G_ = [(dt[t].year, q.e50.dropna().to_numpy()) for t, q in D.groupby('t') if q.e50.notna().sum() > 12]; Z = pd.DataFrame({i: e[np.argsort(rng.random((3000, len(e))), 1)[:, :10]].mean(1) - e.mean() for i, (_, e) in enumerate(G_)}).T; Z.index = [y for y, _ in G_]; w = (Z.groupby(level=0).mean() > 0).mean(); print(f'  隨機達到 ≥80% 年度：{(w >= .8).mean():.1%}；中位 {w.median():.0%}')
print('== 假設偶數的真實優勢和奇數一樣，兩條標準各有多少機率過（逐月值減平均後按年重抽，再加上假設優勢；5,000 次）')
for g in (1, 2):
    v, m = R['c3', g]; y = yo(v); Y = sorted(set(y)); A = {k: v[y == k].to_numpy() for k in Y}; out = []
    for mu in (v.mean(), v.mean() / 2, 2 * v.mean()):
        dem = {k: A[k] - v.mean() + mu for k in Y}; mm_ = np.array([dem[k].mean() for k in Y]); s = rng.choice(mm_, (5000, len(Y))); lo = (s.mean(1) - 1.645 * s.std(1, ddof=1) / len(Y) ** .5) > 0; w80 = (s > 0).mean(1) >= .8; out.append(f'真實優勢 {P(mu)}：平均過（下緣>0）{lo.mean():.0%}、8 成年度過 {w80.mean():.0%}、兩者都過 {(lo & w80).mean():.0%}')
    print(f'  第{"一二"[g - 1]}關｜' + '；'.join(out))
