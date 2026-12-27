"""看過 resid_mom_signals 結果後才加：X1 名單內高殘差較好（+3.5），是不是 T_ld／總漲幅／波動換個說法？
同名單同日去均值後比較；逐項高半−低半；再同時放進迴歸；分年與對稱壓平。舊紀錄 M-459：名單內越強越好，但左右尾同幅變厚、偏態判準不過。"""
s = open('resid_mom_signals.py', encoding='utf-8').read(); exec(s.split("print('\\n①落點")[0]); g = lambda M, a: M[a[:, 0], a[:, 1]]; yr = np.asarray(dt.year); rng = np.random.default_rng(1)
ob = np.where(um, F, np.nan); bm = np.nanmean(ob, 1)[:, None]
for k in ('X1', 'SP'):
    a = sig[k]; D = pd.DataFrame({c: g(M, a) for c, M in P.items()}); D['x'] = g(ob - bm, a); D['l'] = (g(ob, a) - .77 <= -20) * 100.; D['R'] = (g(ob, a) >= 30) * 100.; D['t'] = a[:, 0]; D['y'] = yr[a[:, 0]]; D = D.dropna(); D = D[D.groupby('t').x.transform('size') >= 4]
    ys = D.y.unique(); G = {q: v for q, v in D.groupby('y')}; I = [np.random.default_rng(b).choice(ys, len(ys)) for b in range(500)]
    print(f'\n{k}：{len(D)} 筆、{D.t.nunique()} 個名單日；名單內相關 殘差–T_ld {D["殘差V1"].corr(D["T_ld"]):.2f} 殘差–總漲幅 {D["殘差V1"].corr(D["總漲幅"]):.2f}')
    def hl(z, c, v='x'): h = z.groupby('t')[c].rank(pct=True) > .5; w = z[v] - z.groupby('t')[v].transform('mean'); return w[h].mean() - w[~h].mean()
    for c in P: b = [hl(pd.concat([G[q].assign(t=G[q].t * 100 + n) for n, q in enumerate(i)]), c) for i in I[:300]]; print(f'  同名單 {c} 高半−低半 {hl(D, c):+.2f}（{np.quantile(b,.025):+.2f}～{np.quantile(b,.975):+.2f}；前 {hl(D[D.y<=2015], c):+.2f} 後 {hl(D[D.y>2015], c):+.2f}） 左尾 {hl(D, c, "l"):+.1f} 右尾 {hl(D, c, "R"):+.1f}')
    def reg(z, cs):
        X_ = z[cs] / 100; X_ = X_ - X_.groupby(z.t).transform('mean'); Y = z.x - z.groupby('t').x.transform('mean'); return np.linalg.lstsq(X_.to_numpy(), Y.to_numpy(), rcond=None)[0]
    cs_ = ['殘差V1', 'T_ld', '敏感度', '殘差波動']; b = np.array([reg(pd.concat([G[q].assign(t=G[q].t * 100 + n) for n, q in enumerate(i)]), cs_) for i in I]); e = reg(D, cs_); print('  同時放進（排名 0→100%）', '｜'.join(f'{c} {e[i]:+.1f}（{np.quantile(b[:, i],.025):+.1f}～{np.quantile(b[:, i],.975):+.1f}）' for i, c in enumerate(cs_)))
    lo_, hi_ = D.x.quantile([.05, .95]); print('  兩端各 5% 壓平後 殘差高半−低半', f'{hl(D.assign(x=D.x.clip(lo_, hi_)), "殘差V1"):+.2f}', '分年', {int(q): round(hl(v, '殘差V1'), 1) for q, v in G.items()})
