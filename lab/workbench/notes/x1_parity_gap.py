# 觀察 O-127（全部代碼）：X1 主候選 2021–24 奇數 vs 偶數差距是否罕見——和隨機把股票切兩半比；組成、尾數、集中度。
import sys, io, contextlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
warnings.filterwarnings('ignore')
from data import Base
import wb, engine, full
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init(); atr = np.asarray(wb.f('atrp', n=20).a); um = wb._mask(wb.universe(min_amt_q=0.2, parity='all')); tld = None
d = wb._d(); B = Base(); X = full.FullSim(engine.load_spec('x_dh5'), B); dt = pd.DatetimeIndex(d.dates); par = d.parity == 1; N = d.N; NS = 2000
rd = [t for t in X.rd if pd.Timestamp('2005-01-01') <= dt[t] <= pd.Timestamp('2024-12-31')]; END = pd.Timestamp('2024-12-31'); nx = {t: X.rd[X.rd.index(t) + 1] for t in rd}; rd = [t for t in rd if dt[nx[t]] <= END]; yr = np.array([dt[t].year for t in rd])
amt = np.asarray(B.get('AMT20'), float) if False else None
PER = []
for t in rd:
    u = nx[t]; j = X.lists(t); j = j[X.V[t + 1, j] & (X.OA[t + 1, j] > 0) & ~X.LU[t + 1, j]]; o = X.OA[t + 1, j]; end = np.where(X.OA[u + 1, j] > 0, X.OA[u + 1, j], X.Cf[u + 1, j]); PER.append((j, np.vstack([X.Cf[t + 1:u + 1, j] / o, end / o])))
def sim(h, mn=5, i0=0, i1=None, drop=None):
    """h＝可買的股票（bool N）。回傳 年化、最大回撤、Calmar。"""
    v, pk, mdd, w0 = 1.0, 1.0, 0.0, {}
    for j, G in PER[i0:i1]:
        m = h[j]; jj = j[m]; n = len(jj); w = 1 / max(n, mn); s = set(jj.tolist()); ch = len(s - w0.keys()) * w + sum(q for k, q in w0.items() if k not in s) + sum(abs(w - w0[k]) for k in s & w0.keys()); v *= 1 - ch * .00535
        c = v * (1 - n * w + w * G[:, m].sum(1)) if n else np.full(len(G), v)
        a = np.maximum.accumulate(np.r_[pk, c]); mdd = min(mdd, (c / a[1:] - 1).min()); pk = a[-1]; e = G[-1, m] * w; T_ = 1 - n * w + e.sum(); w0 = {int(k): x / T_ for k, x in zip(jj, e)}; v = c[-1]
    y = v ** (12 / len(PER[i0:i1])) - 1; return y, mdd, y / -mdd if mdd < 0 else np.nan
SEG = {'2005–15': (yr <= 2015), '2016–20': (yr >= 2016) & (yr <= 2020), '2021–24': yr >= 2021, '全期': yr > 0}; IX = {k: (int(np.nonzero(m)[0][0]), int(np.nonzero(m)[0][-1]) + 1) for k, m in SEG.items()}
rng = np.random.default_rng(127); H = rng.random((NS, N)) < .5
print('一、X1 主候選 奇 vs 偶，和 2,000 次隨機切兩半比（差＝奇 − 偶；罕見度＝隨機差距的絕對值 ≥ 實際的比例）'); fm = lambda x: f'{x[0]:+.1%}／{x[1]:.1%}／{x[2]:.2f}'; RS = {}
for k, (a, b) in IX.items():
    o, e, al = sim(par, 5, a, b), sim(~par, 5, a, b), sim(np.ones(N, bool), 10, a, b); Z = np.array([[*sim(h, 5, a, b), *sim(~h, 5, a, b)] for h in H]); D = Z[:, :3] - Z[:, 3:]; RS[k] = Z
    print(f'{k}：奇 {fm(o)}｜偶 {fm(e)}｜全部 {fm(al)}；每月檔數 奇 {np.mean([par[j].sum() for j, _ in PER[a:b]]):.1f} 偶 {np.mean([(~par[j]).sum() for j, _ in PER[a:b]]):.1f}'); q = lambda c, x: f'{(np.abs(D[:, c]) >= abs(x)).mean():.0%}'
    print(f'   隨機切兩半：年化差距 中位 {np.median(np.abs(D[:, 0])) * 100:.0f} 點、九成在 {np.percentile(np.abs(D[:, 0]), 90) * 100:.0f} 點內；Calmar 差距 中位 {np.median(np.abs(D[:, 2])):.2f}、九成內 {np.percentile(np.abs(D[:, 2]), 90):.2f}；半池 Calmar 5～95% {np.percentile(Z[:, 2], 5):.2f}～{np.percentile(Z[:, 2], 95):.2f}。實際差 年化 {(o[0] - e[0]) * 100:+.0f} 點（罕見度 {q(0, o[0] - e[0])}）、Calmar {o[2] - e[2]:+.2f}（{q(2, o[2] - e[2])}）、回撤 {(o[1] - e[1]) * 100:+.0f} 點（{q(1, o[1] - e[1])}）')
mx = np.max([np.abs(RS[k][:, 0] - RS[k][:, 3]) / np.std(RS[k][:, 0] - RS[k][:, 3]) for k in list(IX)[:3]], 0); ac = max(abs(sim(par, 5, *IX[k])[0] - sim(~par, 5, *IX[k])[0]) / np.std(RS[k][:, 0] - RS[k][:, 3]) for k in list(IX)[:3]); print(f'三段中挑差最大的那段（修正事後挑選）：罕見度 {(mx >= ac).mean():.0%}')
print('\n二、其他股池：每月等權報酬 奇 − 偶（點／月；罕見度同上）')
RT = np.full((len(rd), N), np.nan)
for i, t in enumerate(rd): u = nx[t]; a, b = X.OA[t + 1], np.where(X.OA[u + 1] > 0, X.OA[u + 1], X.Cf[u + 1]); ok = X.V[t + 1] & (a > 0) & ~X.LU[t + 1]; RT[i, ok] = b[ok] / a[ok] - 1
def mask(f): M = np.zeros((len(rd), N), bool); [M.__setitem__((i, f(t)), True) for i, t in enumerate(rd)]; return M & np.isfinite(RT)
DH = np.asarray(B.get('DHC250'), float); POOL = {'全市場股池': mask(lambda t: np.nonzero(X.U[t])[0]), '營收池': mask(X.pool), '貼高（離高≤5%）': mask(lambda t: np.nonzero(X.U[t] & (DH[t] >= -.05))[0]), 'X1 名單': mask(X.lists)}
R0 = np.nan_to_num(RT); Hf = H.astype(np.float32)
for nm, M in POOL.items():
    S, C_ = (R0 * M).astype(np.float32), M.astype(np.float32); f = lambda K: (S @ K.T / np.maximum(C_ @ K.T, 1), S @ (1 - K).T / np.maximum(C_ @ (1 - K).T, 1)); a, b = f(Hf); D = a - b; a, b = f(par[None].astype(np.float32)); x = (a - b)[:, 0]
    print(nm, f'每月 {M.sum(1).mean():.0f} 檔（奇 {M[:, par].sum() / M.sum():.0%}）：' + '；'.join(f'{k} {x[m].mean() * 100:+.2f}（{(np.abs(D[m].mean(0)) >= abs(x[m].mean())).mean():.0%}）' for k, m in SEG.items()), f'；奇勝年數 {sum(x[yr == y].mean() > 0 for y in range(2005, 2025))}／20')
print('\n三、尾數 0～9：X1 名單每月平均報酬（減同月名單平均，點）'); dg = np.array([int(''.join(c for c in str(s) if c.isdigit())[-1]) for s in d.sid]); assert ((dg % 2 == 1) == par).all(); M = POOL['X1 名單']; ii, jj = np.nonzero(M); T = pd.DataFrame(dict(i=ii, j=jj, yr=yr[ii], r=RT[ii, jj], dg=dg[jj], odd=par[jj], ind=d.industry[jj])); T['x'] = T.r - T.groupby('i').r.transform('mean')
for k, m in (('2005–20', T.yr <= 2020), ('2021–24', T.yr >= 2021)): g = T[m].groupby('dg').x; print(k, {int(q): f'{v.mean() * 100:+.1f}({len(v)})' for q, v in g})
print('\n四、組成（2021–24 X1 名單）'); T['atr'] = [atr[rd[i], j] for i, j in zip(T.i, T.j)]; AM = np.asarray(B.get('AMT'), float) if 'AMT' in getattr(B, '__dict__', {}) else np.load(LAB / 'cache' / 'panel' / 'AMT.npy', mmap_mode='r'); T['amt'] = [np.nanmean(AM[rd[i] - 19:rd[i] + 1, j]) / 1e8 for i, j in zip(T.i, T.j)]; T['otc'] = [str(z) for z in d.industry[T.j]]
Q = T[T.yr >= 2021]
for o_, q in Q.groupby('odd'): print('奇' if o_ else '偶', f'{len(q)} 筆 {q.j.nunique()} 檔；平均 {q.r.mean():+.2%} 中位 {q.r.median():+.2%}；ATR {q.atr.median():.2%}；成交額中位 {q.amt.median():.2f} 億；≥+30% {(q.r >= .3).mean():.1%} ≤−15% {(q.r <= -.15).mean():.1%}；產業', {k: f'{v:.0%}' for k, v in q.ind.value_counts(normalize=True).head(7).items()})
g = Q.groupby(['ind', 'odd']).r.agg(['mean', 'size']).unstack(); g = g[g['size'].min(axis=1) >= 10]; print((g * 1).round(3).to_string()); Q = Q.assign(rx=Q.r - Q.groupby(['i', 'ind']).r.transform('mean')); W_ = Q.groupby('ind').r.mean(); so, se = (Q[Q.odd == z].ind.value_counts(normalize=True) for z in (True, False)); print(f'奇 − 偶 平均差 {(Q.r[Q.odd].mean() - Q.r[~Q.odd].mean()) * 100:+.2f} 點／筆；其中產業比重不同造成 {(W_ * so.reindex(W_.index).fillna(0) - W_ * se.reindex(W_.index).fillna(0)).sum() * 100:+.2f}')
print('逐年 奇 − 偶（每月點）', {int(y): round((q.r[q.odd].groupby(q.i).mean().mean() - q.r[~q.odd].groupby(q.i).mean().mean()) * 100, 1) for y, q in T.groupby('yr')})
print('\n五、集中度（2021–24）：拿掉貢獻最大的股票（事後才知道，只量依賴度）'); a, b = IX['2021–24']
for nm, h, mn in (('全部', np.ones(N, bool), 10), ('奇', par, 5), ('偶', ~par, 5)):
    ct = np.zeros(N); cn = np.zeros(N)
    for j, G in PER[a:b]: m = j[h[j]]; r = G[-1, h[j]] - 1; w = 1 / max(len(m), mn); ct[m] += w * r; cn[m] += 1
    o_ = np.argsort(-ct); tot = ct.sum(); s = f'{nm}：{(cn > 0).sum()} 檔，總貢獻 {tot * 100:+.0f} 點；最好 5／10 檔占 {ct[o_[:5]].sum() / tot:.0%}／{ct[o_[:10]].sum() / tot:.0%}；原 {fm(sim(h, mn, a, b))}'
    for k in (5, 10): h2 = h.copy(); h2[o_[:k]] = False; s += f'；拿掉 {k} 檔 {fm(sim(h2, mn, a, b))}'
    print(s); print('   最好：', '、'.join(f'{d.name[j]}({d.sid[j]}) {ct[j] * 100:+.0f}' for j in o_[:8]), '｜最差：', '、'.join(f'{d.name[j]} {ct[j] * 100:+.0f}' for j in o_[::-1][:5]))
for k in ('2005–15', '2016–20'):
    a2, b2 = IX[k]; ct = np.zeros(N)
    for j, G in PER[a2:b2]: ct[j] += (G[-1] - 1) / max(len(j), 10)
    o_ = np.argsort(-ct); h2 = np.ones(N, bool); h2[o_[:10]] = False; print(f'{k} 全部：最好 10 檔占 {ct[o_[:10]].sum() / ct.sum():.0%}；原 {fm(sim(np.ones(N, bool), 10, a2, b2))}；拿掉 10 檔 {fm(sim(h2, 10, a2, b2))}')
print('\n六、全市場與貼高池 2021–24 奇數略強：是規律還是巧合')
ind = np.array([str(z) for z in d.industry])
for nm in ('全市場股池', '貼高（離高≤5%）'):
    M = POOL[nm]; m = yr >= 2021; xx = np.where(M, RT, np.nan); xx = xx - np.nanmean(xx, 1, keepdims=True); print(nm)
    for k, q in (('2005–20', yr < 2021), ('2021–24', m)): v = {g_: np.nanmean(np.nanmean(xx[q][:, dg == g_], 1)) * 100 for g_ in range(10)}; print('  ', k, '尾數（點／月）', {g_: round(z, 2) for g_, z in v.items()})
    y_ = {int(y): round(np.nanmean(np.nanmean(xx[yr == y][:, par], 1) - np.nanmean(xx[yr == y][:, ~par], 1)) * 100, 2) for y in range(2005, 2025)}; print('   逐年 奇−偶', y_)
    ia = np.full_like(xx, np.nan)
    for q in np.unique(ind): c = ind == q; ia[:, c] = xx[:, c] - np.nanmean(xx[:, c], 1, keepdims=True)
    cl = np.where(M, np.clip(RT, -.3, .3), np.nan); f = lambda A: (np.nanmean(A[m][:, par], 1) - np.nanmean(A[m][:, ~par], 1)).mean() * 100; md = (np.nanmedian(np.where(M, RT, np.nan)[m][:, par], 1) - np.nanmedian(np.where(M, RT, np.nan)[m][:, ~par], 1)).mean() * 100; print(f'   2021–24：原始 {f(xx):+.2f}；同產業內 {f(ia):+.2f}；報酬截在 ±30% {f(cl):+.2f}；中位數差 {md:+.2f}')
# 16 個檢查（4 股池 × 3 段＋全期）中最罕見者的整體罕見度
P, A = [], []
for nm, M in POOL.items():
    S, C_ = (R0 * M).astype(np.float32), M.astype(np.float32); f = lambda K: S @ K.T / np.maximum(C_ @ K.T, 1) - S @ (1 - K).T / np.maximum(C_ @ (1 - K).T, 1); D, x = f(Hf), f(par[None].astype(np.float32))[:, 0]
    for m in SEG.values(): z = np.abs(D[m].mean(0)); s = z.std() ; sd = D[m].mean(0).std(); P.append(z / sd); A.append(abs(x[m].mean()) / sd)
print(f'16 個檢查裡至少出現一個這麼極端的機率（隨機切）：{(np.max(P, 0) >= max(A)).mean():.0%}')
ov = {nm: round(float((np.abs(RS['2021–24'][:, 0] - RS['2021–24'][:, 3]) >= .1).mean()), 2) for nm in ('年化差 ≥10 點',)}; print('隨機切半、2021–24', ov, '；≥20 點', round(float((np.abs(RS['2021–24'][:, 0] - RS['2021–24'][:, 3]) >= .2).mean()), 2))
