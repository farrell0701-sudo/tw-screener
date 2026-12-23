# 觀察 O-134（奇數）：X1 名單在換股日後第 k 個交易日重算時，「一直都在／掉出去／後來才貼高」三群之後的報酬——為什麼重算名單變差（O-133 追問）。
from pathlib import Path
f_ = Path(__file__).resolve().parent / 'x1_timing_sensitivity.py'; s0_ = f_.read_text(encoding='utf-8'); exec(s0_[:s0_.index("R0, rec0 = run(")].replace('__file__', repr(str(f_))))
DHa, WR, ATR = np.asarray(B.get('DHC250'), float), np.asarray(B.get('WR50'), float), atr; O2 = np.where(X.OA > 0, X.OA, np.nan); bs = [t for t in bd if t >= S0]; rows = []
px = lambda t, j: np.where(X.OA[t, j] > 0, X.OA[t, j], X.Cf[t, j])
for i, t in enumerate(bs[:-1]):
    L0 = lst(t); P0 = X.pool(t); P0 = P0[par[P0]]
    for k in (3, 4, 5, 6, 8, 10, 13):
        s = t + k - 1; e = s + 1; nx_ = bs[i + 1] + k
        if nx_ >= CUTI or e + 20 >= CUTI: continue
        L1 = lst(s); P1 = X.pool(s); P1 = P1[par[P1]]; al_ = np.union1d(P0, P1); ok = X.V[e, al_] & (X.OA[e, al_] > 0) & ~X.LU[e, al_]; al_ = al_[ok]; u = np.nonzero(X.U[s] & X.V[e] & (X.OA[e] > 0) & par)[0]
        r1 = px(nx_, al_) / X.OA[e, al_] - 1; m1 = np.nanmean(px(nx_, u) / X.OA[e, u] - 1); r2 = px(e + 20, al_) / X.OA[e, al_] - 1; m2 = np.nanmean(px(e + 20, u) / X.OA[e, u] - 1); a0, a1 = np.isin(al_, L0), np.isin(al_, L1); g = np.where(a0 & a1, 'A', np.where(a0, 'B', np.where(a1, 'C', 'D')))
        pre = X.Cf[s, al_] / X.Cf[t, al_] - 1; rows.append(pd.DataFrame(dict(k=k, i=i, y=dt[e].year, j=al_, g=g, r=r1, x=r1 - m1, r20=r2, x20=r2 - m2, pre=pre, dh0=DHa[t, al_], dh1=DHa[s, al_], w0=WR[t, al_], w1=WR[s, al_], atr=ATR[s, al_], n0=len(L0), n1=len(L1), inp=np.isin(al_, P0))))
D = pd.concat(rows, ignore_index=True); N_ = {'A': '一直都在', 'B': '掉出去', 'C': '後來才貼高', 'D': '都不符合'}; W = np.array([np.bincount(np.random.default_rng(i).integers(0, 20, 20), minlength=20) for i in range(3000)])
def est(d_, c, a, b=None):
    y = d_.y.to_numpy() - 2005; v = d_[c].to_numpy(float); f = lambda m: (np.bincount(y[m & np.isfinite(v)], v[m & np.isfinite(v)], 20), np.bincount(y[m & np.isfinite(v)], minlength=20)); p, q = f(a); z = W @ p / np.maximum(W @ q, 1); e = p.sum() / q.sum(); h = [p[:11].sum() / q[:11].sum(), p[11:].sum() / q[11:].sum()]
    if b is not None: p, q = f(b); z = z - W @ p / np.maximum(W @ q, 1); e -= p.sum() / q.sum(); h = [h[0] - p[:11].sum() / q[:11].sum(), h[1] - p[11:].sum() / q[11:].sum()]
    return f'{e * 100:+.2f} [{np.percentile(z, 2.5) * 100:+.2f}, {np.percentile(z, 97.5) * 100:+.2f}]（{h[0] * 100:+.2f}／{h[1] * 100:+.2f}）'
print('一、各群之後報酬（到下次同一天換股，減同日股池，點；括號 2005–15／2016–24）')
for k, d_ in D.groupby('k'):
    print(f'第 {k} 天')
    for g in 'ABCD': m = (d_.g == g).to_numpy(); q = d_[m]; print(f'  {N_[g]}：每期 {m.sum() / d_.i.nunique():.1f} 檔；{est(d_, "x", m)}；20 日 {est(d_, "x20", m)}；≤−15% {(q.r <= -.15).mean():.1%} ≥+30% {(q.r >= .3).mean():.1%}；買前漲幅 {q.pre.mean() * 100:+.1f}%、離高 {-q.dh1.median() * 100:.1f}%、ATR {q.atr.median():.1%}')
    G = {g: (d_.g == g).to_numpy() for g in 'ABC'}; print('  後來才貼高 − 掉出去', est(d_, 'x', G['C'], G['B']), '｜後來才貼高 − 一直都在', est(d_, 'x', G['C'], G['A']), '｜掉出去 − 一直都在', est(d_, 'x', G['B'], G['A']))
Z = D[D.k.isin((4, 5, 6, 8, 10))]; G = {g: (Z.g == g).to_numpy() for g in 'ABCD'}; print('\n二、合併第 4、5、6、8、10 天（同一檔會重複，區間以年區塊抽樣）'); 
for g in 'ABCD': q = Z[G[g]]; print(N_[g], est(Z, 'x', G[g]), f'≤−15% {(q.r <= -.15).mean():.1%} ≥+30% {(q.r >= .3).mean():.1%}、平均毛報酬 {q.r.mean():+.2%} 中位 {q.r.median():+.2%}')
print('C − B', est(Z, 'x', G['C'], G['B']), '；C − A', est(Z, 'x', G['C'], G['A']), '；B − A', est(Z, 'x', G['B'], G['A']), '；C − D', est(Z, 'x', G['C'], G['D']))
print('\n三、掉出去的原因／離高多遠'); q = G['B']; wr_ = (Z.w1 >= 20).to_numpy(); dh_ = (Z.dh1 < -.05).to_numpy()
for nm, m in (('只因 W%R 掉出（仍貼高）', q & wr_ & ~dh_), ('離高 5～8%', q & (Z.dh1 < -.05).to_numpy() & (Z.dh1 >= -.08).to_numpy()), ('離高 8～12%', q & (Z.dh1 < -.08).to_numpy() & (Z.dh1 >= -.12).to_numpy()), ('離高 >12%', q & (Z.dh1 < -.12).to_numpy())): print(f'  {nm}：{m.sum()} 筆 {est(Z, "x", m)}；≤−15% {(Z.r[m] <= -.15).mean():.1%} ≥+30% {(Z.r[m] >= .3).mean():.1%}')
print('\n四、後來才貼高的：換股日當時離高多遠／為什麼當時不在名單'); q = G['C']
for nm, m in (('當時離高 ≤5%（只因 W%R 或營收池邊界不過）', q & (Z.dh0 >= -.05).to_numpy()), ('當時離高 5～10%', q & (Z.dh0 < -.05).to_numpy() & (Z.dh0 >= -.10).to_numpy()), ('當時離高 10～20%', q & (Z.dh0 < -.10).to_numpy() & (Z.dh0 >= -.20).to_numpy()), ('當時離高 >20%', q & (Z.dh0 < -.20).to_numpy()), ('換股日不在營收池（之後才進）', q & ~Z.inp.to_numpy())): print(f'  {nm}：{m.sum()} 筆 {est(Z, "x", m) if m.sum() > 40 else "樣本太少"}；換股日到買進已漲 {Z.pre[m].mean() * 100:+.1f}%')
p3 = np.ceil(Z[q].groupby(['k', 'y']).pre.rank(pct=True) * 3).clip(1, 3); 
for v in (1, 2, 3): m = q.copy(); m[q] = (p3 == v).to_numpy(); print(f'  買前漲幅第 {v} 組（{Z.pre[m].mean() * 100:+.1f}%）：{est(Z, "x", m)}')
print('\n五、對組合的影響：把名單換掉的那部分，每期平均差（權重×報酬；重算 − 固定）'); 
for k, d_ in D.groupby('k'):
    a = d_[d_.g.isin(['A', 'B'])].groupby('i').r.agg(['sum', 'size']); b = d_[d_.g.isin(['A', 'C'])].groupby('i').r.agg(['sum', 'size']); ix = range(d_.i.min(), d_.i.max() + 1); f = lambda z: (z['sum'] / z['size'].clip(lower=5)).reindex(ix).fillna(0); fx, rs_ = f(a), f(b); wa = d_[d_.g == 'A'].groupby('i').r.sum(); print(f'第 {k} 天：重算 − 固定 {(rs_ - fx).mean() * 100:+.2f} 點／期；檔數 固定 {a["size"].mean():.1f} 重算 {b["size"].mean():.1f}；名單 0 檔的期數 固定 {len(ix) - len(a)} 重算 {len(ix) - len(b)}')
print('\n六、對照：不是 X1，只看「貼高」本身——營收池外的一般貼高股，同樣定義的三群（第 5 天）'); rows = []
for i, t in enumerate(bs[:-1]):
    s = t + 4; e = s + 1; nx_ = bs[i + 1] + 5
    if nx_ >= CUTI: continue
    u = np.nonzero(X.U[s] & X.U[t] & X.V[e] & (X.OA[e] > 0) & par & ~X.LU[e])[0]; u = u[~np.isin(u, X.pool(t))]; r = px(nx_, u) / X.OA[e, u] - 1; q0, q1 = (DHa[t, u] >= -.05) & (WR[t, u] < 20), (DHa[s, u] >= -.05) & (WR[s, u] < 20); rows.append(pd.DataFrame(dict(y=dt[e].year, x=r - np.nanmean(r), r=r, g=np.where(q0 & q1, 'A', np.where(q0, 'B', np.where(q1, 'C', 'D'))))))
Q = pd.concat(rows, ignore_index=True); GG = {g: (Q.g == g).to_numpy() for g in 'ABCD'}
for g in 'ABC': print(' ', N_[g], GG[g].sum(), est(Q, 'x', GG[g]))
print('  C − B', est(Q, 'x', GG['C'], GG['B']))
