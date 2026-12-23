# 觀察 O-131（奇數）：X1 名單每期依 20 日 ATR% 分 5 組，各組占總策略獲利多少；賺、賠、回撤段分開看。沿用 x1_calm_signals.py。
from pathlib import Path
f0 = Path(__file__).resolve().parent / 'x1_calm_signals.py'; s0_ = f0.read_text(encoding='utf-8'); exec(s0_[:s0_.index("poolnear = lambda")].replace("print(", "(lambda *a: None)("))
rows, nav, W0 = [], [], {}; v = 1.0
for i, t in enumerate(rd):
    j, G = gx(t, odd(t)); n = len(j); w = 1 / max(n, MN); v0 = v
    d_ = dict.fromkeys(j.tolist(), w); out_ = {k: x for k, x in W0.items() if k not in d_}; v *= 1 - .00535 * (sum(abs(w - W0.get(k, 0)) for k in d_) + sum(out_.values()))
    q = np.ceil(pd.Series(atr[t, j]).rank(pct=True, method='first').to_numpy() * 5).clip(1, 5).astype(int) if n else np.zeros(0, int); c = v * (1 - n * w + w * G.sum(1)) if n else np.full(len(G), v)
    for a, g, k in zip(j, range(n), q): rows.append((i, t, a, k, atr[t, a], w, G[-1, g] - 1, w * (G[-1, g] - 1 - .0107), v0))
    nav.append(c); T_ = c[-1] / v; W0 = {int(a): w * G[-1, g] / T_ for a, g in zip(j, range(n))}; v = c[-1]
D = pd.DataFrame(rows, columns=['i', 't', 'j', 'q', 'a', 'w', 'r', 'ct', 'v0']); D['yr'] = yr[D.i]; D['net'] = D.r - .0107; D['money'] = D.ct * D.v0
print(f'名單 {len(D)} 筆、{len(rd)} 期；每期 <5 檔的期數 {(D.groupby("i").size() < 5).sum()}（組別不完整）；總淨值 {v:.1f} 倍')
def tab(X, nm):
    tot = X.ct.sum(); print(f'\n{nm}（獲利＝權重×淨報酬加總，總 {tot * 100:+.0f} 點）'); 
    for k, g in X.groupby('q'): print(f'第 {k} 組 ATR 中位 {g.a.median():.1%}：{len(g)} 筆（資金占 {g.w.sum() / X.w.sum():.0%}）；獲利占 {g.ct.sum() / tot:.0%}（{g.ct.sum() * 100:+.0f} 點）；賺錢股合計 {g.ct[g.ct > 0].sum() * 100:+.0f}（占全部賺的 {g.ct[g.ct > 0].sum() / X.ct[X.ct > 0].sum():.0%}）、賠錢股合計 {g.ct[g.ct < 0].sum() * 100:+.0f}（占全部賠的 {g.ct[g.ct < 0].sum() / X.ct[X.ct < 0].sum():.0%}）；賺÷賠 {-g.ct[g.ct > 0].sum() / g.ct[g.ct < 0].sum():.2f}；勝率 {(g.net > 0).mean():.0%}；最好 10 筆占本組獲利 {g.ct.nlargest(10).sum() / g.ct.sum():.0%}')
tab(D, '一、全期 2005～2024-11'); tab(D[D.yr <= 2015], '2005–15'); tab(D[D.yr > 2015], '2016–24')
W5 = np.array([np.bincount(np.random.default_rng(900 + i).integers(0, 20, 20), minlength=20) for i in range(2000)]); M = np.array([[D.ct[(D.q == k) & (D.yr == y)].sum() for y in range(2005, 2025)] for k in range(1, 6)]); Z = W5 @ M.T; Z = Z / Z.sum(1, keepdims=True); print('\n獲利占比 95% 區間（年區塊）', {k + 1: f'{np.percentile(Z[:, k], 2.5):.0%}～{np.percentile(Z[:, k], 97.5):.0%}' for k in range(5)}, '；第 5 組 > 第 1 組 機率', f'{(Z[:, 4] > Z[:, 0]).mean():.0%}'); print('實際金額加權占比（含複利，後期權重大）', {k: f'{x:.0%}' for k, x in (D.groupby('q').money.sum() / D.money.sum()).items()})
print('逐年各組獲利（點）'); print((pd.DataFrame(M.T * 100, index=range(2005, 2025), columns=range(1, 6)).round(0).astype(int)).T.to_string())
s = pd.Series([x[-1] for x in nav]); mn = D.groupby('i').ct.sum(); bad = mn[mn <= mn.quantile(.1)].index; X = D[D.i.isin(bad)]; print(f'\n二、最差 10% 的月份（{len(bad)} 期，平均 {mn[bad].mean():.1%}）各組占虧損', {k: f'{x:.0%}' for k, x in (X.groupby("q").ct.sum() / X.ct.sum()).items()}); good = mn[mn >= mn.quantile(.9)].index; X = D[D.i.isin(good)]; print(f'最好 10% 的月份（平均 {mn[good].mean():.1%}）各組占獲利', {k: f'{x:.0%}' for k, x in (X.groupby("q").ct.sum() / X.ct.sum()).items()})
z = np.concatenate(nav); own = np.concatenate([[i] * len(x) for i, x in enumerate(nav)]); pk = np.maximum.accumulate(z); dd = z / pk - 1; g = np.cumsum(z == pk); w5 = pd.Series(dd).groupby(g).agg(['min', 'idxmin']).nsmallest(5, 'min'); acc = np.zeros(5)
for m_, l in w5.itertuples(index=False): a = int(np.nonzero(z[:l + 1] == pk[l])[0][-1]); per = range(own[a] + 1, own[l]) if own[l] - own[a] > 2 else range(own[a], own[l] + 1); X = D[D.i.isin(per)]; x = X.groupby('q').ct.sum().reindex(range(1, 6)).fillna(0) * 100; acc += x.to_numpy(); print(f'深回撤 {m_:.0%}（{dt[rd[own[a]]].date()} 期～{dt[rd[own[l]]].date()} 期，取完整月份近似）各組點數', x.round(1).tolist())
print('5 段合計占虧損', [f'{q:.0%}' for q in acc / acc.sum()])
print('\n三、固定 ATR 區間'); D['b'] = pd.cut(D.a, [0, .015, .025, .035, .045, 1], labels=['<1.5%', '1.5～2.5%', '2.5～3.5%', '3.5～4.5%', '≥4.5%'])
for k, g in D.groupby('b', observed=True): print(k, f'{len(g)} 筆、資金 {g.w.sum() / D.w.sum():.0%}、獲利 {g.ct.sum() / D.ct.sum():.0%}（{g.ct[g.yr <= 2015].sum() / D.ct[D.yr <= 2015].sum():.0%}／{g.ct[g.yr > 2015].sum() / D.ct[D.yr > 2015].sum():.0%}）、每單位資金 {g.ct.sum() / g.w.sum():+.2%}、賺÷賠 {-g.ct[g.ct > 0].sum() / g.ct[g.ct < 0].sum():.2f}')
