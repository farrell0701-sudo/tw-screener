"""看過 rev_high_hv_match 結果後才加（不列判準）：①營收創高的增量是不是高波動區特有（各區同日迴歸，控制 5 個價格排名）
②X1 型／非 X1 型的營收創高股，直接和股池比（減同日股池、扣成本後左尾），也就是「實際買這批」的樣子。"""
s = open('rev_high_hv_match.py', encoding='utf-8').read(); a, b = s.split("TRT = val &"); exec(a); 
ys = np.unique(yr); yi = np.searchsorted(ys, yr); rng = np.random.default_rng(1); Wb = np.stack([np.bincount(rng.integers(0, len(ys), len(ys)), minlength=len(ys)) for _ in range(2000)])
exec('def summ' + s.split('def summ')[1].split("col = 't j")[0]); X1T = (D250 >= -5) & (WR < 20)
base = ok & np.isfinite(R4) & np.isfinite(F5) & np.isfinite(R12) & np.isfinite(R20) & np.isfinite(D50)
REG = {'高價差高波動': HV, '階梯': ST, '價差≥5% 其他低中波動': ok & (si >= 3) & (ai <= 2) & ~ST, '價差5～20% 高波動': ok & (si >= 3) & (si <= 4) & (ai >= 3), '價差<5%': ok & (si < 3)}
for nm, m in REG.items():
    r = []
    for t in range(len(day)):
        al = np.nonzero(m[t] & base[t])[0]; h = R4[t, al] > .9
        if len(al) < 20 or h.sum() < 2 or (~h).sum() < 10: continue
        Z = np.column_stack([np.ones(len(al)), h] + [pd.Series(X[t, al]).rank(pct=True) - .5 for X in (SP, AP, R12, D50, R20)]).astype(float); r.append((t, np.linalg.lstsq(Z, F5[t, al], rcond=None)[0][1], h.sum()))
    r = np.array(r); print(f'① {nm} {len(r)} 日', summ(r[:, 0].astype(int), r[:, 1], np.minimum(r[:, 2] / 10, 1))[0])
pm = np.nanmean(np.where(um, F5, np.nan), 1); hi = R4 > .9; reb = (D250 < -5) 
for nm, m in {'高波動 營收創高 X1型': HV & hi & X1T, '高波動 營收創高 非X1型': HV & hi & ~X1T, '高波動 非營收創高': HV & ~hi, '全部 營收創高 X1型': ok & hi & X1T, '低中波動(價差≥5) 營收創高 非X1型': ok & hi & ~X1T & (si >= 3) & (ai <= 2)}.items():
    g = m & base; n = g.sum(1); t = np.nonzero(n)[0]; mean = np.where(g, F5, 0).sum(1)[t] / n[t]; w = np.minimum(n[t] / 10, 1); L = (g & (F5 <= -19.23)).sum() / g.sum(); R = (g & (F5 >= 30)).sum() / g.sum()
    print(f'② {nm} 每日中位 {np.median(n):.0f} 檔｜原始 {np.average(mean, weights=w):+.2f}｜減股池', summ(t, mean - pm[t], w)[0], f'｜左尾 {L:.1%} 右尾 {R:.1%} 中位 {np.median(F5[g]):+.2f}')
