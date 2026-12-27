import io, contextlib
exec(open('qt_momentum_match.py').read().split("col = 't j")[0])
col = 't j q c qL cL qR cR qW cW n spq spc apq apc rq rc cmed'.split()
A = pd.DataFrame(rows['A'], columns=col); A['date'] = d.dates[A.t]; K = A.groupby('t').filter(lambda x: len(x) >= 3)
A2 = K.astype({'qL': float}).groupby('date').mean(numeric_only=True); A2['mk'] = [MK[int(t)] for t in A2.t]
Cc = pd.DataFrame(rows['C'], columns=col); Cc['date'] = d.dates[Cc.t]; C2 = Cc.groupby('date').mean(numeric_only=True)
pm = pd.Series({d.dates[t]: 0 for t in A2.t.astype(int)}, dtype=float)
for t in A2.t.astype(int):
    p = um[t] & par & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(F[t]) & np.isfinite(R120[t]); pm[d.dates[t]] = F[t, p].mean()
# 1 手算
O = np.asarray(d.O)
for r in A.sample(4, random_state=7).itertuples():
    e, x = O[r.t+1, r.j], O[r.t+51, r.j]; print(str(d.dates[r.t])[:10], d.sid[r.j], f'價差{SP[r.t,r.j]:.1f} ATR{AP[r.t,r.j]:.2f} 進{e:.2f} 出{x:.2f} 手算{(x/e-1)*100:+.2f} 程式{r.q:+.2f}')
print('最後出場日', d.dates[int(A.t.max())+51])
# 2 beta
s = A2.q - A2.c; X = np.c_[np.ones(len(s)), A2.mk]; 
def reg(y, X): return np.linalg.lstsq(X, y, rcond=None)[0]
rng = np.random.default_rng(2); yy = s.index.year; ys = np.unique(yy); pos = {a: np.nonzero(yy == a)[0] for a in ys}
def bt(fn): 
    b = [fn(np.concatenate([pos[a] for a in rng.choice(ys, len(ys))])) for _ in range(2000)]; return np.quantile(b, [.025, .975], axis=0).round(2)
v = s.to_numpy(); print('差＝alpha＋beta×大盤', reg(v, X).round(3), bt(lambda i: reg(v[i], X[i])).tolist(), '大盤均值', A2.mk.mean().round(2))
print('各組對大盤 beta：QT', reg(A2.q, X).round(2), '對照', reg(A2.c, X).round(2))
for nm, msk in (('大盤漲', A2.mk > 0), ('大盤跌', A2.mk <= 0)): print(nm, msk.sum(), f'差 {s[msk].mean():+.2f}')
# 3 2x2 拆解（減股池）
for nm, y in (('QT', A2.q), ('只有動能(A對照)', A2.c), ('只有低波動(C對照)', C2.c.reindex(A2.index))):
    z = (y - pm).to_numpy(); q = bt(lambda i: np.nanmean(z[i])); print(nm, f'減股池 {np.nanmean(z):+.2f}', q.tolist())
# 4 去極端
lo, hi = K.q.quantile(.95), None; k = K.copy()
w = lambda x: x.clip(*np.quantile(np.r_[k.q, k.c], [.05, .95]))
kk = k.assign(qq=w(k.q), cc=w(k.c)).groupby('date').mean(numeric_only=True); print('壓掉兩端5%後差', f'{(kk.qq-kk.cc).mean():+.2f}')
kt = k[k.q < k.q.quantile(.95)].groupby('date').mean(numeric_only=True); print('只拿掉QT最好5%（刻意不公平）', f'{(kt.q-kt.c).mean():+.2f}')
# 5 假訊號：QT 股 → 其對照池隨機（把非QT、價差≥10 的股票隨機抽同數量當假QT）
pl = []
for b in range(100):
    dd = []
    for t in A2.t.astype(int):
        o = np.nonzero(um[t] & par & ~QT[t] & (SP[t] >= 10) & np.isfinite(F[t]) & np.isfinite(AP[t]))[0]
        if len(o) < 12: continue
        f = rng.choice(o, min(len(o)//3, int((A.t == t).sum())), replace=False); rest = np.setdiff1d(o, f); x = []
        for j in f:
            ds = np.abs(SP[t, rest] - SP[t, j]); c = np.nonzero(ds <= max(2, .1*SP[t, j]))[0]
            if len(c): x.append(F[t, j] - F[t, rest[c[np.argsort(ds[c])[:5]]]].mean())
        if len(x) >= 3: dd.append(np.mean(x))
    pl.append(np.mean(dd))
print('假訊號 100 次：平均', np.mean(pl).round(2), '範圍', np.quantile(pl, [.025, .975]).round(2), '最大', max(pl).round(2))
