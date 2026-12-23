# 觀察 O-136（奇數）：公布期（1 日收盤→換股日收盤）「怎麼漲上來」與「市場認同」的可挖特徵。樣本＝X1 名單（換股日貼高）；另看「1 日未貼高、公布期才漲上來」。沿用 x1_near_high_date.py。
# 事前標準：①兩期同號 ②95% 區間不含 0 ③右尾增幅 ≥ 左尾增幅 2 倍（且右尾增加）。
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'x1_near_high_date.py'; s1_ = f_.read_text(encoding='utf-8'); exec(s1_[:s1_.index("al = np.ones(A1 - A0, bool); R0, rec0")].replace('Path(__file__)', 'Path(' + repr(str(f_)) + ')'))
exec(s1_[s1_.index("W = np.array([np.bincount"):s1_.index("rows = []; px")]); px = lambda t, j: np.where(X.OA[t, j] > 0, X.OA[t, j], X.Cf[t, j]); ind = np.array([str(z) for z in d.industry]); VOL = np.asarray(d.V, float); need = sorted({t for t in bs}); ix = {t: i for i, t in enumerate(need)}
def g_(_f, **k): a = np.asarray(wb.f(_f, **k).a[need], np.float32); wb._MEM.clear(); return a
F = {'年增驚喜': g_('rev_surprise'), '投信買超（公布期約 5 日）': g_('inst_net', who='trust', n=5), '外資買超（約 5 日）': g_('inst_net', who='foreign', n=5)}; prev = np.full(d.N, np.nan); rows = []; Cx = X.Cf; mk = np.asarray(d.taiex_tr, float)
for i, t in enumerate(bs[:-1]):
    D1 = day(t, (0, 1)); e, n_ = t + 1, bs[i + 1] + 1; u = np.nonzero(X.U[t] & par & VV[e] & (X.OA[e] > 0) & ~X.LU[e])[0]; r = px(n_, u) / X.OA[e, u] - 1; m_ = np.nanmean(r); al2 = np.nonzero(X.U[t] & (Cx[D1] > 0))[0]; wA = Cx[t, al2] / Cx[D1, al2] - 1; mw = np.nanmean(wA); imean = pd.Series(wA).groupby(ind[al2]).agg(['mean', 'size']); win = np.full(d.N, np.nan); win[al2] = wA - mw
    j = revp[t][nh(t, revp[t])]; k = np.isin(u, j); j, rj = u[k], r[k]; P = Cx[D1:t + 1, j]; ok = (P > 0).all(0); lr = np.diff(np.log(np.where(P > 0, P, np.nan)), axis=0); pb = (P / np.maximum.accumulate(P, 0) - 1).min(0); tot = lr.sum(0); v0 = np.nanmean(np.where(VOL[D1 - 59:D1 + 1, j] > 0, VOL[D1 - 59:D1 + 1, j], np.nan), 0); v1 = np.nanmean(VOL[D1 + 1:t + 1, j], 0); im = imean['mean'].reindex(ind[j]).to_numpy(); isz = imean['size'].reindex(ind[j]).to_numpy()
    if len(j): rows.append(pd.DataFrame({'i': i, 'y': dt[e].year, 'r': rj, 'x': rj - m_, 'new': ~nh(D1, j), 'n': len(lr), 'atr': atr[t, j], '公布期漲幅': np.exp(tot) - 1, '上漲天數比例': (lr > 0).mean(0), '最大回檔（越高＝回檔越小）': pb, '漲勢效率（淨漲÷總波動）': tot / np.abs(lr).sum(0), '最大單日占比': np.where(tot > .02, lr.max(0) / tot, np.nan), '最大單日漲幅÷ATR': lr.max(0) / atr[t, j], '公布期量比（對前 60 日）': v1 / v0, '產業一起漲（產業平均超額）': np.where(isz >= 5, im - mw, np.nan), '個股贏產業': np.where(isz >= 5, np.exp(tot) - 1 - im, np.nan), '上月公布期漲幅': prev[j]} | {q: a[ix[t], j] for q, a in F.items()}))
    prev = win.copy()
D = pd.concat(rows, ignore_index=True); D = D[np.isfinite(D['公布期漲幅'])].reset_index(drop=True); nw = D.new.to_numpy(bool); al = np.ones(len(D), bool)
print(f'X1 名單 {len(D)} 筆、公布期才漲上來 {nw.sum()} 筆；公布期平均 {D.n.mean():.1f} 個交易日')
print('\n一、是不是連續上漲、沒有大回檔？（中位數；公布期才漲上來 vs 1 日就貼高）'); 
for c in ('公布期漲幅', '上漲天數比例', '最大回檔（越高＝回檔越小）', '漲勢效率（淨漲÷總波動）', '最大單日占比'): print(f'  {c}：{D[c][nw].median():.2f} vs {D[c][~nw].median():.2f}')
pb = D['最大回檔（越高＝回檔越小）']; print('  公布期才漲上來：完全沒有回檔 >1% 的', f'{(pb[nw] > -.01).mean():.0%}、回檔 1～3% {((pb[nw] <= -.01) & (pb[nw] > -.03)).mean():.0%}、3～5% {((pb[nw] <= -.03) & (pb[nw] > -.05)).mean():.0%}、>5% {(pb[nw] <= -.05).mean():.0%}；每天都漲（≥80% 天數）{(D["上漲天數比例"][nw] >= .8).mean():.0%}；單日貢獻過半 {(D["最大單日占比"][nw] >= .5).mean():.0%}')
FE = [c for c in D.columns if c not in ('i', 'y', 'r', 'x', 'new', 'n')]; print('\n二、各特徵：名單內同月分高低兩半，之後報酬差（點）')
def hl(c, base):
    s = D[c].where(base); p = s.groupby(D.i).rank(pct=True, method='average'); n = s.groupby(D.i).transform('count'); return (p > .5).to_numpy() & (n >= 2).to_numpy(), (p <= .5).to_numpy() & (n >= 2).to_numpy()
def tail(h, l): a = [(D.r[m] <= -.15).mean() * 100 for m in (l, h)]; b = [(D.r[m] >= .3).mean() * 100 for m in (l, h)]; return a, b
for nm, base in (('X1 名單', al), ('公布期才漲上來', nw)):
    print(nm)
    for c in FE:
        h, l = hl(c, base); a, b = tail(h, l); s = est(D, 'x', h, l); v = [float(z) for z in __import__('re').findall(r'[+-]\d+\.\d+', s)]; ok = v[3] * v[4] > 0 and v[1] * v[2] > 0 and ((b[1] - b[0]) * np.sign(v[0]) >= 2 * max((a[1] - a[0]) * np.sign(v[0]), 0)) and (b[1] - b[0]) * np.sign(v[0]) > 0; print(f'  {c}：{s}；≤−15% {a[0]:.1f}→{a[1]:.1f}、≥+30% {b[0]:.1f}→{b[1]:.1f} {"★過三項" if ok else ""}')
print('\n三、控制公布期漲幅與波動後還有沒有用（同月百分位迴歸，最低→最高，點）'); yi = D.y.to_numpy() - 2005; rk = lambda c: (D.groupby('i')[c].rank(pct=True) - .5).fillna(0).to_numpy(); yv = (D.x - D.groupby('i').x.transform('mean')).to_numpy()
for c in FE:
    if c in ('公布期漲幅', 'atr'): continue
    Z = np.column_stack([rk(c), rk('公布期漲幅'), rk('atr')]); Z = Z - pd.DataFrame(Z).groupby(D.i.to_numpy()).transform('mean').to_numpy(); XX = np.array([Z[yi == q].T @ Z[yi == q] for q in range(20)]); XY = np.array([Z[yi == q].T @ yv[yi == q] for q in range(20)]); s = lambda a: np.linalg.solve(XX[a].sum(0), XY[a].sum(0))[0] * 100; bq = np.array([np.linalg.solve(np.tensordot(w, XX, 1) + 1e-6 * np.eye(3), w @ XY)[0] for w in W]) * 100; print(f'  {c}：{s(slice(0, 20)):+.1f} [{np.percentile(bq, 2.5):+.1f}, {np.percentile(bq, 97.5):+.1f}]（{s(slice(0, 11)):+.1f}／{s(slice(11, 20)):+.1f}）')
print('\n四、營收驚喜 × 公布期漲幅（各分高低，超額／≤−15%／≥+30%；兩期）'); a, b = hl('年增驚喜', al), hl('公布期漲幅', al)
for n1, p in (('驚喜高', a[0]), ('驚喜低', a[1])):
    for n2, q in (('漲多', b[0]), ('漲少', b[1])): m = p & q; print(f'  {n1}・{n2}：{m.sum()} 筆 {est(D, "x", m)}；{(D.r[m] <= -.15).mean():.1%}／{(D.r[m] >= .3).mean():.1%}')
print('\n五、同樣的漲法特徵，在營收池外的貼高股有沒有用（對照）'); rows = []
for i, t in enumerate(bs[:-1]):
    D1 = day(t, (0, 1)); e, n_ = t + 1, bs[i + 1] + 1; u = np.nonzero(X.U[t] & par & VV[e] & (X.OA[e] > 0) & ~X.LU[e])[0]; r = px(n_, u) / X.OA[e, u] - 1; m_ = np.nanmean(r); k = nh(t, u) & ~np.isin(u, revp[t]); j = u[k]; P = Cx[D1:t + 1, j]; lr = np.diff(np.log(np.where(P > 0, P, np.nan)), axis=0); v0 = np.nanmean(np.where(VOL[D1 - 59:D1 + 1, j] > 0, VOL[D1 - 59:D1 + 1, j], np.nan), 0)
    if len(j): rows.append(pd.DataFrame({'i': i, 'y': dt[e].year, 'r': r[k], 'x': r[k] - m_, '最大回檔（越高＝回檔越小）': (P / np.maximum.accumulate(P, 0) - 1).min(0), '漲勢效率（淨漲÷總波動）': lr.sum(0) / np.abs(lr).sum(0), '最大單日漲幅÷ATR': lr.max(0) / atr[t, j], '公布期量比（對前 60 日）': np.nanmean(VOL[D1 + 1:t + 1, j], 0) / v0}))
D = pd.concat(rows, ignore_index=True)
for c in ('最大回檔（越高＝回檔越小）', '漲勢效率（淨漲÷總波動）', '最大單日漲幅÷ATR', '公布期量比（對前 60 日）'): h, l = hl(c, np.ones(len(D), bool)); a, b = tail(h, l); print(f'  {c}：{est(D, "x", h, l)}；≤−15% {a[0]:.1f}→{a[1]:.1f}、≥+30% {b[0]:.1f}→{b[1]:.1f}')
