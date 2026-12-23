# 觀察 O-118（奇數）：貼高但營收訊號已消失（近 1～2 個月有、本月沒有）的股票為什麼比 X1 當月訊號弱——漲不動、反轉、還是營收轉弱？附「近 2～3 個月有訊號＋現在貼高」名單。資料沿用 rev_signal_delay.py。
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'rev_signal_delay.py'; src = f_.read_text(encoding='utf-8'); exec(src[:src.index("print(f'訊號（營收池")].replace('__file__', repr(str(f_))))
Cf = pd.DataFrame(d.C).ffill(limit=60).to_numpy(np.float32); X = near & wr; s2 = lag(SGo, 2); A, F1, F2 = s0 & X, s1 & ~s0 & X, s2 & ~s1 & ~s0 & X; F = F1 | F2; N0 = el & X & ~np.any([lag(SGo, k) for k in range(7)], 0)
rk = np.full((n, d.N), np.nan)
for i, t in enumerate(rd): j = np.nonzero(U[t] & np.isfinite(R4[t]))[0]; rk[i, j] = pd.Series(R4[t, j]).rank(pct=True) if len(j) else np.nan
rows = []
for i, t in enumerate(rd):
    if not ok[i] or dates[t] > pd.Timestamp('2024-08-31'): continue
    bj = np.nonzero(um[t] & np.isfinite(d.O[t + 1]))[0]; base = np.nanmean(Cf[t + 1:t + 61][:, bj] / d.O[t + 1, bj], 0 + 1) - 1
    for g, M in (('A 本月有訊號', A), ('F 訊號已消失', F), ('N 沒營收訊號', N0)):
        for j in np.nonzero(M[i] & np.isfinite(E50[i]))[0]:
            p = Cf[t + 1:t + 61, j] / d.O[t + 1, j] - 1; ls = 1 if F1[i, j] else 2 if F2[i, j] else 0; ts = rd[i - ls]; at = atr[t, j]; p5 = p[:50]
            fp = lambda u, l: (lambda a, b: 1 if a < b else -1 if b < a else 0)(*(np.argmax(q) if q.any() else 99 for q in (p5 >= u, p5 <= -l)))
            rows.append((g, i, j, yr[i], E50[i, j], R50[i, j], fp(.10, .10), fp(4 * at, 4 * at), np.nanmax(p5), np.nanmin(p5), at, rk[i, j], Cf[t, j] / Cf[ts, j] - 1 if ls else np.nan, ls, DH[t, j], *(p - base)))
D = pd.DataFrame(rows, columns=['g', 'i', 'j', 'yr', 'e', 'r', 'f10', 'fa', 'mx', 'mn', 'atr', 'rk', 'since', 'ls', 'dh'] + [f'd{k}' for k in range(1, 61)]); ys_ = D.yr.to_numpy() - 2005
def ci(v, a, b=None):
    v = v.to_numpy(float) if hasattr(v, 'to_numpy') else v; a = np.asarray(a); q = lambda m: (np.bincount(ys_[m], v[m], 20), np.bincount(ys_[m], minlength=20)); s, c = q(a); e = s.sum() / c.sum(); z = WT @ s / np.maximum(WT @ c, 1)
    if b is not None: b = np.asarray(b); s, c = q(b); e -= s.sum() / c.sum(); z = z - WT @ s / np.maximum(WT @ c, 1)
    return f'{e * 100:+.2f} [{np.percentile(z, 2.5) * 100:+.2f}, {np.percentile(z, 97.5) * 100:+.2f}]'
G = {k: (D.g == k).to_numpy() for k in ('A 本月有訊號', 'F 訊號已消失', 'N 沒營收訊號')}; a, f, nn_ = G.values(); print('一、基本'); 
for k, m in G.items():
    v = D[m]; print(f'{k}：{len(v)} 筆；50 日超額 {ci(D.e, m)}；中位淨 {v.r.median() * 100:+.1f}%；左尾 {(v.r <= -.2).mean():.1%} 右尾 {(v.r >= .3).mean():.1%}；ATR {v.atr.median():.2%}；期間最高 中位 {v.mx.median():+.1%}、最低 中位 {v.mn.median():+.1%}'); print('    先到 ±10%：先漲 {:.0%}、先跌 {:.0%}、都沒到 {:.0%}｜先到 ±4 倍 ATR：先漲 {:.0%}、先跌 {:.0%}、都沒到 {:.0%}'.format(*[(v.f10 == q).mean() for q in (1, -1, 0)], *[(v.fa == q).mean() for q in (1, -1, 0)]))
print('F − A：超額', ci(D.e, f, a), '先漲10%', ci((D.f10 == 1).astype(float), f, a), '先跌10%', ci((D.f10 == -1).astype(float), f, a), '都沒到', ci((D.f10 == 0).astype(float), f, a), '左尾', ci((D.r <= -.2).astype(float), f, a), '右尾', ci((D.r >= .3).astype(float), f, a))
print('\n二、落後的點數來自哪一段（50 日超額分段：各段 占比×平均 的差）'); bn = [-9, -.15, -.05, .05, .15, .30, 99]; lb = ['≤−15%', '−15～−5%', '−5～+5%', '+5～+15%', '+15～+30%', '>+30%']; q = pd.cut(D.e, bn, labels=lb); print(pd.DataFrame({'占比A': [((q == l) & a).sum() / a.sum() for l in lb], '占比F': [((q == l) & f).sum() / f.sum() for l in lb], '貢獻A': [D.e[(q == l) & a].sum() / a.sum() * 100 for l in lb], '貢獻F': [D.e[(q == l) & f].sum() / f.sum() * 100 for l in lb]}, index=lb).assign(差=lambda z: z.貢獻F - z.貢獻A).round(3).to_string())
print('\n三、平均走勢（累積超額，點）'); ks = [1, 5, 10, 20, 30, 40, 50, 60]; print(pd.DataFrame({k: [D.loc[m, f'd{z}'].mean() * 100 for z in ks] for k, m in G.items()}, index=ks).round(2).T.to_string()); print('F − A 第 1～20 日', ci(D.d20, f, a), '第 21～50 日', ci(D.d50 - D.d20, f, a))
fl = lambda m: [round(float(D.loc[m, f'd{z}'].mean() * 100), 2) for z in range(1, 61)]; json.dump({k[0]: fl(m) for k, m in G.items()}, open('/tmp/o118.json', 'w'))
print('\n四、F 內部：為什麼訊號消失')
def grp(nm, v, edges, labels):
    c = pd.cut(v, edges, labels=labels)
    for l in labels: m = f & (c == l).to_numpy(); print(f'  {nm} {l}：{m.sum()} 筆；50 日超額 {ci(D.e, m)}；vs A {ci(D.e, m, a)}；先跌10% {(D.f10[m] == -1).mean():.0%} 先漲10% {(D.f10[m] == 1).mean():.0%}；左尾 {(D.r[m] <= -.2).mean():.1%} 右尾 {(D.r[m] >= .3).mean():.1%}；兩期 {D.e[m & (D.yr <= 2015)].mean() * 100:+.1f}／{D.e[m & (D.yr > 2015)].mean() * 100:+.1f}')
grp('本月營收排名', D.rk, [0, .5, .75, .9], ['後 50%', '50～75%', '75～90%']); grp('訊號後已漲', D.since, [-9, 0, .10, .20, 9], ['≤0%', '0～10%', '10～20%', '>20%']); grp('距訊號', D.ls, [0, 1.5, 9], ['1 個月', '2 個月']); grp('離高', D.dh, [-.051, -.02, -.0001, 1], ['2～5%', '0～2%', '創高當天'])
print('\n五、名單：每月等權、1／max(n,5)（奇數，對應全部代碼的 10）、抱到換股、每月來回成本 0.77% × 換掉比例'); E1r = np.full((n, d.N), np.nan)
for i, t in enumerate(rd[:-1]): r = d.Ofill[rd[i + 1] + 1] / d.O[t + 1] - 1; r[d.LUL[t + 1]] = np.nan; E1r[i] = r
bt = np.asarray(d.taiex_tr, float); mk = np.array([bt[rd[i + 1] + 1] / bt[t + 1] - 1 if i + 1 < n else np.nan for i, t in enumerate(rd)]); ma = pd.Series(bt).rolling(200).mean().to_numpy(); bear = np.array([bt[t - 1] < ma[t - 1] for t in rd])
for nm, M in (('X1 現行（本月）', A), ('近 2 個月', A | F1), ('近 3 個月', A | F), ('近 6 個月', np.any([lag(SGo, k) for k in range(6)], 0) & X), ('只有 F', F)):
    w = np.where(M & np.isfinite(E1r), 1., 0.); c = w.sum(1); w = w / np.maximum(c, 5)[:, None]; pw = np.vstack([np.zeros((1, d.N)), w[:-1]]); to = np.abs(w - pw).sum(1) / 2; s = (w * np.nan_to_num(E1r)).sum(1) - to * COST; k = ok & np.isfinite(mk); o = []
    for q in (k & (yr <= 2015), k & (yr > 2015)): z = s[q]; cu = np.cumprod(1 + z); y = cu[-1] ** (12 / len(z)) - 1; dd = (cu / np.maximum.accumulate(np.r_[1, cu])[1:] - 1).min(); o.append(f'年化 {y:.1%} 月底回撤 {dd:.1%} 比 {y / -dd:.2f} 夏普 {z.mean() / z.std() * 12 ** .5:.2f}')
    print(f'{nm}：每月 {c[k].mean():.1f} 檔；曝險 {w.sum(1)[k].mean():.0%}（200 日線下 {w.sum(1)[k & bear].mean():.0%}、2008 年 {w.sum(1)[yr == 2008].mean():.0%}）；每月換掉 {to[k].mean():.0%}｜{o[0]}｜{o[1]}')
print('\n六、扣掉波動：F 每檔配同月 A 中 ATR 最近的 3 檔（相對差 ≤15%）'); o = []; GA = {i: g for i, g in D[a].groupby('i')}
for x in D[f][['i', 'yr', 'e', 'atr', 'r', 'd20', 'ls']].itertuples():
    g = GA.get(x.i)
    if g is None: continue
    w = np.abs(g.atr.to_numpy() / x.atr - 1); q = np.argsort(w)[:3]; q = q[w[q] <= .15]
    if len(q): o.append((x.yr, x.ls, x.e, g.e.to_numpy()[q].mean(), (x.r >= .3) * 1., (g.r.to_numpy()[q] >= .3).mean(), (x.r <= -.2) * 1., (g.r.to_numpy()[q] <= -.2).mean()))
Mx = pd.DataFrame(o, columns=['yr', 'ls', 'e', 'ce', 'h', 'ch', 'l', 'cl']); ys_ = Mx.yr.to_numpy() - 2005; al = np.ones(len(Mx), bool)
for nm, u, v in (('50 日超額', 'e', 'ce'), ('右尾', 'h', 'ch'), ('左尾', 'l', 'cl')): print(nm, f'F {Mx[u].mean() * 100:+.2f} vs A {Mx[v].mean() * 100:+.2f}；差', ci(Mx[u] - Mx[v], al), '；兩期', [round((Mx[u] - Mx[v])[k].mean() * 100, 2) for k in (Mx.yr <= 2015, Mx.yr > 2015)], '；距 1／2 個月', [round((Mx[u] - Mx[v])[Mx.ls == k].mean() * 100, 2) for k in (1, 2)], 'n', len(Mx))
ys_ = D.yr.to_numpy() - 2005; tm = D.i.isin(set(D.i[a]) & set(D.i[f])).to_numpy(); print('同月都有兩組者：F − A', ci(D.e, f & tm, a & tm))
