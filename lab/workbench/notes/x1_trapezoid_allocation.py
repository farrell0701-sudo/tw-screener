# 觀察 O-138（奇數）：用「波動 × 離高」表的小梯形（使用者提出）或整張表決定 X1 權重，是否勝過簡單的 ATR 縮小。沿用 x1_calm_signals.py。
from pathlib import Path
f0 = Path(__file__).resolve().parent / 'x1_calm_signals.py'; s0_ = f0.read_text(encoding='utf-8'); exec(s0_[:s0_.index("poolnear = lambda")].replace('Path(__file__)', 'Path(' + repr(str(f0)) + ')').replace("print(", "(lambda *a: None)("))
F50 = wb._fwd(50); SUR = np.asarray(wb.f('rev_surprise').a); XB, YB = np.array([2, 5, 10, 20, 30]), np.array([1.5, 2.5, 3.5, 4.5]); LX, LY = ['0~2', '2~5', '5~10', '10~20', '20~30', '>30'], ['<1.5', '1.5~2.5', '2.5~3.5', '3.5~4.5', '>=4.5']
cell = lambda t, j: (np.searchsorted(YB, atr[t, j] * 100, side='right'), np.searchsorted(XB, -DHa[t, j] * 100, side='left')); TZ = {(3, 1), (2, 0), (2, 1), (1, 0)}; inT = lambda t, j: np.array([(a, b) in TZ for a, b in zip(*cell(t, j))], bool)
TT = int(dt.searchsorted(pd.Timestamp('2024-11-24'), side='right')); rows = []
for t in rd:
    p = X.pool(t); p = p[par[p] & np.isfinite(DHa[t, p]) & np.isfinite(atr[t, p])]; a, b = cell(t, p); r5 = F50[t, p] - .0077 if t + 51 < TT else np.full(len(p), np.nan); u = nx[t]; o = X.OA[t + 1, p]; ok = X.V[t + 1, p] & (o > 0) & ~X.LU[t + 1, p]; r = np.where(X.OA[u + 1, p] > 0, X.OA[u + 1, p], X.Cf[u + 1, p]) / np.where(o > 0, o, np.nan) - 1 - .0107; rows.append(pd.DataFrame(dict(t=t, y=dt[t].year, ya=a, xa=b, r=np.where(ok, r, np.nan), r5=np.where(ok, r5, np.nan), x1=np.isin(p, odd(t)), wr=WR[t, p])))
D = pd.concat(rows, ignore_index=True); D['tz'] = [(a, b) in TZ for a, b in zip(D.ya, D.xa)]; D['near'] = D.xa <= 1
for c in ('r', 'r5'): D['x_' + c] = D[c] - D.groupby('t')[c].transform('mean')
W = np.array([np.bincount(np.random.default_rng(i).integers(0, 20, 20), minlength=20) for i in range(3000)])
def dif(D_, c, h, l): y = D_.y.to_numpy() - 2005; v = D_[c].to_numpy(float); k = np.isfinite(v); f = lambda m: (np.bincount(y[m & k], v[m & k], 20), np.bincount(y[m & k], minlength=20)); (a, na), (b, nb) = f(h), f(l); z = W @ a / np.maximum(W @ na, 1) - W @ b / np.maximum(W @ nb, 1); g = lambda s: a[s].sum() / na[s].sum() - b[s].sum() / nb[s].sum(); return f'{g(slice(0, 20)) * 100:+.2f} [{np.percentile(z, 2.5) * 100:+.2f}, {np.percentile(z, 97.5) * 100:+.2f}]（{g(slice(0, 11)) * 100:+.2f}／{g(slice(11, 20)) * 100:+.2f}）'
def lv(q): z = q.r5.dropna(); return f'50 日 {z.mean() * 100:+.1f}%、大跌 {(z <= -.2).mean():.1%}、大漲 {(z >= .3).mean():.1%}、報酬÷波動 {z.mean() / z.std():.2f}'
print('一、梯形 vs 其他貼高（離高 ≤5%）格子'); 
for nm, Q in (('營收池貼高股', D[D.near]), ('X1 名單（再加 W%R）', D[D.x1])):
    Q = Q.reset_index(drop=True); h = Q.tz.to_numpy(bool); print(nm, f'梯形占 {h.mean():.0%}'); 
    for s, m in (('全期', np.ones(len(Q), bool)), ('2005–15', (Q.y <= 2015).to_numpy()), ('2016–24', (Q.y > 2015).to_numpy())): print(f'  {s} 梯形：{lv(Q[h & m])}｜其他：{lv(Q[~h & m])}')
    lowv = (Q.ya <= 1).to_numpy() & ~h; hiv = (Q.ya >= 3).to_numpy() & ~h; print('  梯形 − 其他 50 日', dif(Q, 'x_r5', h, ~h), '；到換股', dif(Q, 'x_r', h, ~h), '\n  其中 對更低波動格', dif(Q, 'x_r', h, lowv), '；對更高波動格', dif(Q, 'x_r', h, hiv))
print('\n二、細部邊界可不可信'); T_ = lambda Q, c: Q.groupby(['ya', 'xa'])[c]; near = D[D.near]
A, B2 = near[near.y <= 2015], near[near.y > 2015]; sharpe = lambda q: q.mean() / q.std(); a, b = T_(A, 'r5').apply(sharpe), T_(B2, 'r5').apply(sharpe); la, lb = T_(A, 'r5').apply(lambda q: (q.dropna() <= -.2).mean()), T_(B2, 'r5').apply(lambda q: (q.dropna() <= -.2).mean()); ma, mb = T_(A, 'r5').mean(), T_(B2, 'r5').mean()
print('10 個貼高格 前後期排名相關：平均報酬', round(ma.corr(mb, method='spearman'), 2), '、大跌率', round(la.corr(lb, method='spearman'), 2), '、報酬÷波動', round(a.corr(b, method='spearman'), 2)); print(pd.DataFrame({'前 報酬÷波動': a, '後': b, '前 大跌': la, '後 大跌': lb, '前 平均': ma, '後 平均': mb}).round(3).to_string()); print('前期最好 4 格', [f'{LY[i]}×{LX[j]}' for i, j in a.nlargest(4).index], '；後期最好 4 格', [f'{LY[i]}×{LX[j]}' for i, j in b.nlargest(4).index])
c1, c0 = near[(near.ya == 3) & (near.xa == 1)], near[(near.ya == 3) & (near.xa == 0)]; ym = lambda q: (np.bincount(q.y[q.r5.notna()] - 2005, (q.r5[q.r5.notna()] <= -.2).astype(float), 20), np.bincount(q.y[q.r5.notna()] - 2005, minlength=20)); (p, n1), (q_, n2) = ym(c0), ym(c1); z = W @ p / (W @ n1) - W @ q_ / (W @ n2); print('波動 3.5~4.5% 的 離高 0~2% − 2~5% 大跌率差', f'{(p.sum() / n1.sum() - q_.sum() / n2.sum()) * 100:+.1f} 點 [{np.percentile(z, 2.5) * 100:+.1f}, {np.percentile(z, 97.5) * 100:+.1f}]')
# 三、組合
def norm(w, n): return np.minimum(w / w.sum() * min(1, n / MN), .25) if w.sum() > 0 else w
sz = lambda x: lambda t, j: norm(np.minimum(1, x / np.clip(np.nan_to_num(atr[t, j], nan=.03), .008, None)), len(j)); tilt = lambda lo: lambda t, j: norm(np.where(inT(t, j), 1, lo), len(j))
def table(Q): g = T_(Q, 'r5'); k = g.mean() / g.var(); n = g.count(); k = (k * n + (Q.r5.mean() / Q.r5.var()) * 100) / (n + 100); return {ix: max(v, .1) for ix, v in k.items()}
def tw(tb): m = np.median(list(tb.values())); return lambda t, j: norm(np.array([tb.get(c, m) for c in zip(*cell(t, j))]), len(j))
TA, TB, TF = table(A), table(B2), table(near); cross = lambda t, j: (tw(TB) if dt[t].year <= 2015 else tw(TA))(t, j)
only = lambda t: (lambda j: j[inT(t, j)])(odd(t)); FT = {}
for t in rd: j = odd(t); q = int(dt.searchsorted(pd.Timestamp(dt[t].year, dt[t].month, 1), side='right')) - 1; rk = lambda v: pd.Series(v).rank(pct=True, method='average').fillna(.5).to_numpy(); FT[t] = (j, rk(SUR[t, j]), rk(X.Cf[t, j] / np.where(X.Cf[q, j] > 0, X.Cf[q, j], np.nan) - 1))
rem = lambda t: (lambda j, a, b: j[~((a <= .5) & (b <= .5))] if len(j) >= 4 else j)(*FT[t])
V = {'X1 現行': (odd, eq), '波動縮小 2.5%（簡單版）': (odd, sz(.025)), '只買梯形': (only, eq), '梯形 1、其他 0.5': (odd, tilt(.5)), '梯形 1、其他 0.33': (odd, tilt(.33)), '整張表分配（用全期的表＝偷看）': (odd, tw(TF)), '整張表分配（用另一段時期的表）': (odd, cross), '剔弱＋波動縮小': (rem, sz(.025)), '剔弱＋梯形 1、其他 0.5': (rem, tilt(.5)), '剔弱＋整張表（另一段時期）': (rem, cross)}
RES = {k: run(*v) for k, v in V.items()}; b0 = RES['X1 現行']; WT = W[:2000] / 20; print('\n三、放進 X1（奇數；年化／回撤／Calmar 2005–15｜2016–24/11；省下的錢分給其他檔、單檔上限 25%）')
for k, o in RES.items(): dy = np.bincount(yr - 2005, [np.sum(np.log1p(x)) - np.sum(np.log1p(y)) for x, y in zip(o[0], b0[0])], 20); z = WT @ dy; m = np.sort([np.prod(1 + x) - 1 for x in o[0]]); print(f'{k}：{fm(met(o[0], E_))}｜{fm(met(o[0], ~E_))}；檔數 {o[2].mean():.1f}、曝險 {o[1].mean():.0%}；最差 5% 月 {m[:len(m) // 20].mean():.1%}；每年−現行 {dy.mean() * 100:+.1f} [{np.percentile(z, 2.5) * 100:+.1f}, {np.percentile(z, 97.5) * 100:+.1f}]')
print('\n表的相對權重（中位＝1）：'); 
for nm, tb in (('前期表', TA), ('後期表', TB)): md = np.median(list(tb.values())); print(nm, {f'{LY[i]}×{LX[j]}': round(v / md, 2) for (i, j), v in sorted(tb.items())})
rng = np.random.default_rng(138); al4 = [(i, j) for i in range(5) for j in range(2)]; import itertools; Z = []
for s in itertools.combinations(al4, 4): S_ = set(s); f = lambda t, j: norm(np.where(np.array([c in S_ for c in zip(*cell(t, j))], bool), 1, .5), len(j)); o = run(odd, f)[0]; Z.append([s, met(o, E_)[2], met(o, ~E_)[2]])
c = np.array([[z[1], z[2]] for z in Z]); me = [met(RES['梯形 1、其他 0.5'][0], k)[2] for k in (E_, ~E_)]; print(f'\n四、任選 4 格加倍的全部 {len(Z)} 種：梯形排名（由好到差）前期 {(c[:, 0] > me[0]).sum() + 1}、後期 {(c[:, 1] > me[1]).sum() + 1}；前後期 Calmar 排名相關 {pd.Series(c[:, 0]).corr(pd.Series(c[:, 1]), method="spearman"):.2f}；前期最好的 10 種到後期平均 {c[np.argsort(-c[:, 0])[:10], 1].mean():.2f}（全部平均 {c[:, 1].mean():.2f}、現行 {met(b0[0], ~E_)[2]:.2f}）')
