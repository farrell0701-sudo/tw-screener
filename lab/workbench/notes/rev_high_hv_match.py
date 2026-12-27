"""觀察（奇數、2005-01～2024-08）：高價差高波動區裡「營收創高」的優勢，扣掉同日、漲幅與波動相近的股票後還剩多少（接 O-188 C7）
【執行前覆盤，寫於看結果之前；容許範圍只依配對率決定，沒有看報酬】
問題：R4 前 10% 的優勢是營收自己的資訊，還是只是挑到走勢較好的股票？
舊紀錄：O-054（未配對 +4.9）、O-132（營收池內距高與波動）、O-159（營收創高控制其他營收面向後 +2.9）；同日價格配對沒做過。
處理組：價差 ≥20% 且 ATR% ≥3.24（O-054 ②區）、R4（rev_high 3,24）當日股池百分位 >0.9。
配對（同日、同區、奇數，距離＝各項差÷容許範圍的和，取最近 3 檔）：
  主 A＝對照 R4 ≤0.9（真正的替代品）；價差差 ≤1.5×max(2,15%)、ATR 差 ≤0.9 點、120 日漲幅差 ≤1.5×max(5 點,25%)
  A40＝同 A 但對照 R4 ≤0.4（O-054 原對照）
  B＝A 再加 距 50 日高 差 ≤7.5 點、20 日漲幅差 ≤12 點（近期走勢也相近）
報酬：wb._fwd(50)（主）、60；隔日開盤進。左尾＝扣 0.77% ≤−20%、右尾 ≥+30%。
取樣：全部交易日；加權（主）＝min(當日配到檔數÷10,1)，並列每天等權、每檔等權；18 個起點都報。
區間：年區塊抽樣 2000 次。
判準（事前固定）：
  獨立資訊＝主 A 與 B 都：差 >0、95% 下界 >0、兩期皆 >0、≥16／18 起點 >0
  只是走勢＝B 的區間含 0
  其他＝不下結論。左尾另外報。
事前預期：由約 +4.4 縮到約 +3，仍成立（75%）。
第二方法（查核）：同日同區內，報酬對 R4 前 10% 與 價差、ATR、120 日漲幅、距高、20 日漲幅的當日排名做迴歸，看 R4 的係數。
分組觀察（不列判準）：X1 型（離 250 日高 ≤5% 且 W%R50 <20）與非 X1 型；離營收公布的遠近（起點）。
已知限制：樣本內（O-054 看過）；高波動股成本與滑價較高（兩組相同，差不受影響）；營收含少量事後更正（M-484）；2013～2014 的 R4 受會計口徑影響，另報去掉的結果；偶數與保留集不看。"""
src = open('resample_offsets.py', encoding='utf-8').read(); exec(src.split("hc = rk(")[0])
R12 = A('mom', n=120, skip=0)[day] * 100; R20 = A('ret', n=20)[day] * 100; D50 = DH * 100; D250 = A('dist_high', n=250)[day] * 100; WR = A('wr', n=50)[day]
F5, F6 = FW[50] * 100, FW[60] * 100; val = HV & np.isfinite(R4) & np.isfinite(F5) & np.isfinite(R12) & np.isfinite(R20) & np.isfinite(D50)
TRT = val & (R4 > .9); X1T = (D250 >= -5) & (WR < 20); rows = {'A': [], 'A40': [], 'B': []}; reg = []; raw = []
for t in range(len(day)):
    js = np.nonzero(TRT[t])[0]; al = np.nonzero(val[t])[0]
    if len(js) == 0: continue
    raw.append((t, len(js), F5[t, js].mean(), F5[t, al[R4[t, al] <= .4]].mean() if (R4[t, al] <= .4).any() else np.nan))
    oa = al[R4[t, al] <= .9]
    for j in js:
        a, b, c = (abs(X[t, oa] - X[t, j]) / w for X, w in ((SP, 1.5 * max(2, .15 * SP[t, j])), (AP, .9), (R12, 1.5 * max(5, .25 * abs(R12[t, j])))))
        e, g = abs(D50[t, oa] - D50[t, j]) / 7.5, abs(R20[t, oa] - R20[t, j]) / 12; okA = (a <= 1) & (b <= 1) & (c <= 1)
        for nm, m, dist in (('A', okA, a + b + c), ('A40', okA & (R4[t, oa] <= .4), a + b + c), ('B', okA & (e <= 1) & (g <= 1), a + b + c + e + g)):
            q = np.nonzero(m)[0]
            if not len(q): continue
            p = oa[q[np.argsort(dist[q], kind='stable')[:3]]]; x = F5[t, p]
            rows[nm].append((t, j, F5[t, j], x.mean(), F6[t, j], np.nanmean(F6[t, p]) if np.isfinite(F6[t, p]).any() else np.nan, F5[t, j] <= -19.23, (x <= -19.23).mean(), F5[t, j] >= 30, (x >= 30).mean(), X1T[t, j],
                             *sum(([X[t, j], X[t, p].mean()] for X in (SP, AP, R12, D50, R20, R4)), [])))
    if len(al) >= 30 and 3 <= len(js):
        Z = np.column_stack([np.ones(len(al)), R4[t, al] > .9] + [pd.Series(X[t, al]).rank(pct=True) - .5 for X in (SP, AP, R12, D50, R20)]).astype(float); reg.append((t, np.linalg.lstsq(Z, F5[t, al], rcond=None)[0][1], len(js)))
ys = np.unique(yr); yi = np.searchsorted(ys, yr); rng = np.random.default_rng(1); Wb = np.stack([np.bincount(rng.integers(0, len(ys), len(ys)), minlength=len(ys)) for _ in range(2000)])
def summ(t, v, w):
    t = np.asarray(t); v = np.asarray(v, float); w = np.asarray(w, float); g = np.isfinite(v); t, v, w = t[g], v[g], w[g]; N = np.bincount(yi[t], w * v, len(ys)); M = np.bincount(yi[t], w, len(ys)); b = (Wb @ N) / (Wb @ M)
    off = np.array([np.average(v[k[t] == j], weights=w[k[t] == j]) for j in range(1, 19)]); a = yr[t] < 2016
    return f'{np.average(v, weights=w):+.2f}（{np.nanquantile(b,.025):+.2f}～{np.nanquantile(b,.975):+.2f}）前 {np.average(v[a], weights=w[a]):+.2f} 後 {np.average(v[~a], weights=w[~a]):+.2f} 起點 {off.min():+.2f}～{off.max():+.2f} 正 {(off>0).sum()}/18', off
col = 't j q c q6 c6 qL cL qR cR x1 sp0 sp1 ap0 ap1 r0 r1 d0 d1 m0 m1 rk0 rk1'.split()
RW = pd.DataFrame(raw, columns='t n q c40'.split()); print('未配對（對照 ≤40%）', summ(RW.t, RW.q - RW.c40, np.minimum(RW.n / 10, 1))[0]); print('處理組', int(RW.n.sum()), '檔日；每日中位', RW.n.median())
keep = {}
for nm in rows:
    D = pd.DataFrame(rows[nm], columns=col).astype({c: float for c in col[2:]}); keep[nm] = D; g = D.groupby('t'); n = g.size(); m = g.mean(); w = np.minimum(n / 10, 1)
    print(f'\n== {nm}：配到 {len(D)/RW.n.sum():.0%}、{len(m)} 日'); print('  平衡 處理｜對照：' + '  '.join(f'{l} {D[a].mean():.1f}｜{D[b].mean():.1f}' for l, a, b in (('價差', 'sp0', 'sp1'), ('ATR', 'ap0', 'ap1'), ('120日', 'r0', 'r1'), ('距50高', 'd0', 'd1'), ('20日', 'm0', 'm1'), ('R4位', 'rk0', 'rk1'))))
    print('  50日 處理', round(np.average(m.q, weights=w), 2), '對照', round(np.average(m.c, weights=w), 2)); s, off = summ(m.index, m.q - m.c, w); print('  主加權', s); print('   各起點', off.round(1).tolist())
    print('  每天等權', summ(m.index, m.q - m.c, np.ones(len(m)))[0]); print('  每檔等權', summ(m.index, m.q - m.c, n)[0]); print('  60日', summ(m.index, m.q6 - m.c6, w)[0])
    for l, a, b in (('左尾', 'qL', 'cL'), ('右尾', 'qR', 'cR')): print(f'  {l} {np.average(m[a], weights=w):.1%} vs {np.average(m[b], weights=w):.1%} 差', summ(m.index, (m[a] - m[b]) * 100, w)[0])
    lo, hi = np.quantile(np.r_[D.q, D.c], [.05, .95]); z = D.assign(z=D.q.clip(lo, hi) - D.c.clip(lo, hi)).groupby('t').z.mean(); print('  兩組同一上下限壓平', f'{np.average(z, weights=w):+.2f}')
    y = pd.Series(yr[m.index]); dd = (m.q - m.c); nz = ~y.isin([2013, 2014]).to_numpy(); print('  去 2013–14', f'{np.average(dd[nz], weights=w[nz]):+.2f}', '分年', {int(a): round(np.average(dd[(y == a).to_numpy()], weights=w[(y == a).to_numpy()]), 1) for a in ys})
    for l, x in (('X1 型', D[D.x1 == 1]), ('非 X1 型', D[D.x1 == 0])): h = x.groupby('t'); mm = h.mean(); print(f'  {l} {len(x)/len(D):.0%}', summ(mm.index, mm.q - mm.c, np.minimum(h.size() / 10, 1))[0], f'左尾 {x.qL.mean():.1%}|{x.cL.mean():.1%}')
G = pd.DataFrame(reg, columns='t b n'.split()); print('\n迴歸查核（控制 5 個價格排名）R4 係數', summ(G.t, G.b, np.minimum(G.n / 10, 1))[0])
# 抽查與假訊號
r_ = keep['A'].sample(3, random_state=5); O = np.asarray(d.O)
for x in r_.itertuples(): T0 = day[int(x.t)]; j = int(x.j); print('抽查', str(ds[T0])[:10], d.sid[j], f'手算 {(O[T0+51, j]/O[T0+1, j]-1)*100:+.2f} 程式 {x.q:+.2f}')
pl = []
for b in range(60):
    v = []
    for t in range(b % 20, len(day), 20):
        o = np.nonzero(val[t] & (R4[t] <= .9))[0]; n = min(int(TRT[t].sum()), len(o) // 3)
        if n < 3: continue
        f = rng.choice(o, n, replace=False); re_ = np.setdiff1d(o, f); u = []
        for j in f:
            a, bb, c = (abs(X[t, re_] - X[t, j]) / w for X, w in ((SP, 1.5 * max(2, .15 * SP[t, j])), (AP, .9), (R12, 1.5 * max(5, .25 * abs(R12[t, j]))))); q = np.nonzero((a <= 1) & (bb <= 1) & (c <= 1))[0]
            if len(q): u.append(F5[t, j] - F5[t, re_[q[np.argsort((a + bb + c)[q])[:3]]]].mean())
        if len(u) >= 3: v.append(np.mean(u))
    pl.append(np.mean(v))
print('假訊號 60 次 平均', round(np.mean(pl), 2), '範圍', np.quantile(pl, [.025, .975]).round(2))
