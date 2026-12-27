"""看過 qt_momentum_match_regime 結果後才加的檢查（不列判準）：O-186 的 +2.42 是否依賴「每月第一個交易日」。
每月第 k 個交易日（k＝1～18）各跑一次同一主口徑（≥3 檔），看 18 個起點的分布；左尾同報。"""
import io, contextlib
src = open('qt_momentum_match_regime.py', encoding='utf-8').read(); exec(src.split("M = table(")[0])
ds = d.dates; ok = np.nonzero((ds >= '2005-01-01') & (ds <= '2024-08-31'))[0]
s = pd.Series(ok, index=ds[ok]); kth = s.groupby(s.index.to_period('M')).cumcount() + 1
D = table(ok); D['k'] = kth.to_numpy(); D = D[(D.n >= 3) & (D.k <= 18)]; D['s'] = D.q - D.c; D['dL'] = (D.qL - D.cL) * 100
D['d_pool'] = D.q - D.pool; D['c_pool'] = D.c - D.pool; D['per'] = np.where(D.index < '2016', '前', '後')
g = D.groupby('k'); T = pd.DataFrame({'月': g.size(), '差': g.s.mean(), '前': D[D.per == '前'].groupby('k').s.mean(), '後': D[D.per == '後'].groupby('k').s.mean(), '左尾差': g.dL.mean(), 'QT減股池': g.d_pool.mean(), '對照減股池': g.c_pool.mean(),
 '多': D[D.bull].groupby('k').s.mean(), '空': D[~D.bull].groupby('k').s.mean(), '200上': D[D.ma].groupby('k').s.mean(), '200下': D[~D.ma].groupby('k').s.mean(), '空左尾差': D[~D.bull].groupby('k').dL.mean(), '200下左尾差': D[~D.ma].groupby('k').dL.mean()})
print(T.round(2).to_string()); print('18 起點平均\n', T.mean().round(2).to_string()); print('最小最大\n', T.agg(['min', 'max']).round(2).to_string())
# 全部交易日，年區塊抽樣
y = D.index.year; ys = np.unique(y); idx = {a: np.nonzero(y == a)[0] for a in ys}
def ci(v, m=None):
    v = np.asarray(v, float); m = np.ones(len(v), bool) if m is None else np.asarray(m, bool); b = []
    for _ in range(2000):
        i = np.concatenate([idx[a] for a in rng.choice(ys, len(ys))]); i = i[m[i]]; b.append(v[i].mean())
    q = np.quantile(b, [.025, .975]); return f'{v[m].mean():+.2f}（{q[0]:+.2f}～{q[1]:+.2f}）'
print('全部交易日', len(D), ' 平均差', ci(D.s), '前', ci(D.s, D.per == '前'), '後', ci(D.s, D.per == '後'), '左尾差', ci(D.dL))
for nm, m in (('多空點上', D.bull), ('多空點下', ~D.bull), ('200上', D.ma), ('200下', ~D.ma), ('多空點下且200上', ~D.bull & D.ma), ('多空點下且200下', ~D.bull & ~D.ma)):
    print(nm, int(m.sum()), '平均差', ci(D.s, m), '左尾差', ci(D.dL, m), 'QT減股池', ci(D.d_pool, m), '對照減股池', ci(D.c_pool, m))
print('分年', D.groupby(y).s.mean().round(1).to_dict())
b = pd.cut(D.nq, [0, 9, 19, 39, 999]); print(D.groupby(b, observed=True).agg(日=('s', 'size'), 差=('s', 'mean'), 左尾=('dL', 'mean'), m200上=('ma', 'mean')).round(2))
w = D.n; print('依檔數加權', round(np.average(D.s, weights=w), 2))
