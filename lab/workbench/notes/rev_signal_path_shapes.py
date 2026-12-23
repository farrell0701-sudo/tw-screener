# 觀察 O-140（奇數）：營收池「新訊號」出現後 60 個交易日的走勢型態（使用者提出）
# 事前寫定：
#   事件＝換股日進營收池（U 內 R4M 前 10%）、且前 3 個換股日都不在池 → 同檔 60 日內幾乎不重疊；奇數、訊號到第 61 日 ≤ 2024-11-24
#   走勢＝隔日開盤買進後每日收盤累計對數報酬 ÷ 訊號日 ATR%（去掉「波動大所以漲跌大」）
#   分型態只用前 20 日（k-means 6 群，中心只用 2005–15 估）；之後＝第 21 日開盤 → 第 61 日開盤，扣同日全部事件平均
#   「型態有用」標準：某型態之後 |超額| ≥ 1.5 點、按年抽樣 95% 不含 0、兩期同號、且比「沒有營收訊號、同型態」的股票同方向更大
#   先知道答案的陷阱：另用完整 60 日分型態，只示範後見之明，不可使用
import sys, io, contextlib, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
from M494 import setup
d, B, X, dt, SUR, wb = setup()
with contextlib.redirect_stdout(io.StringIO()): AT = np.asarray(wb.f('atrp', n=20).a)
U, R4, DH = np.asarray(B.get('U'), bool), np.asarray(B.get('R4M')), np.asarray(B.get('DHC250')); Cf = np.asarray(X.Cf, float); O, OF = np.asarray(d.O), np.asarray(d.Ofill); LUL = np.asarray(d.LUL, bool); odd = np.asarray(d.parity) == 1
END = int(dt.searchsorted(pd.Timestamp('2024-11-24'), side='right')) - 1; rd = [t for t in X.rd if dt[t] >= pd.Timestamp('2004-09-01') and t + 61 <= END]
pool = np.zeros((len(rd), d.N), bool); el = np.zeros((len(rd), d.N), bool)
for i, t in enumerate(rd):
    u = U[t] & np.isfinite(R4[t]); el[i] = u
    if u.sum() > 50: pool[i] = u & (R4[t] >= np.nanquantile(R4[t][u], .9))
ev, nv = [], []; rng = np.random.default_rng(0)
for i, t in enumerate(rd):
    if i < 3 or dt[t] < pd.Timestamp('2005-01-01'): continue
    old = pool[i - 3:i].any(0); g = odd & np.isfinite(O[t + 1]) & ~LUL[t + 1] & np.isfinite(AT[t]) & (AT[t] > .003); ev += [(t, j) for j in np.nonzero(pool[i] & ~old & g)[0]]
    c = np.nonzero(el[i] & ~pool[i] & ~old & g)[0]; nv += [(t, j) for j in rng.choice(c, min(len(c), 120), replace=False)]
def pack(E):
    t, j = np.array(E).T; P = np.log(np.stack([Cf[t + k, j] for k in range(1, 61)], 1) / O[t + 1, j][:, None]); a = AT[t, j]
    f = lambda n, m: np.where(np.isfinite(O[t + n, j]) & ~LUL[t + n, j], OF[t + m, j] / O[t + n, j] - 1, np.nan)
    D = pd.DataFrame(dict(t=t, j=j, y=dt[t].year, atr=a, nh=DH[t, j] >= -.05, r20=np.exp(P[:, 19]) - 1, late=f(21, 61), l10=f(11, 61), l40=f(41, 61), full=f(1, 61))); ok = np.isfinite(P).all(1) & np.isfinite(D[['late', 'l10', 'l40', 'full']]).all(1).to_numpy(); return D[ok].reset_index(drop=True), P[ok]
E1, P1 = pack(ev); E0, P0 = pack(nv)
for D in (E1, E0):
    for c in ('late', 'l10', 'l40', 'full'): D['x_' + c] = D[c] - D.groupby('t')[c].transform('mean')
Z1, Z0 = P1 / E1.atr.to_numpy()[:, None], P0 / E0.atr.to_numpy()[:, None]
print(f'新訊號 {len(E1)} 筆（{E1.j.nunique()} 檔、每次 {len(E1) / E1.t.nunique():.1f} 檔）；對照（無營收訊號）{len(E0)} 筆；買進到第 61 日 平均 {E1.full.mean():+.1%} vs 對照 {E0.full.mean():+.1%}')
m = lambda D, c: D.groupby('t')[c].mean(); q = [(f'第 {a}～{b} 日', a, b) for a, b in ((1, 21), (21, 41), (41, 61))]
def seg(D, a, b): t, j = D.t.to_numpy(), D.j.to_numpy(); return pd.Series(OF[t + b, j] / OF[t + a, j] - 1).groupby(D.t.to_numpy()).mean()
print('消化：', '；'.join(f'{n} 新訊號 − 對照 {(seg(E1, a, b) - seg(E0, a, b)).mean() * 100:+.2f}' for n, a, b in q))
def km(A, K, seed=0, it=100, tr=10):
    best = None; g = np.random.default_rng(seed)
    for _ in range(tr):
        c = A[g.choice(len(A), K, replace=False)]
        for _ in range(it):
            l = ((A[:, None] - c[None]) ** 2).sum(2).argmin(1); n = np.array([A[l == k].mean(0) if (l == k).any() else c[k] for k in range(K)])
            if np.allclose(n, c): break
            c = n
        s = ((A - c[l]) ** 2).sum()
        if best is None or s < best[0]: best = (s, c)
    return best[1]
lab = lambda A, c: ((A[:, None] - c[None]) ** 2).sum(2).argmin(1); clip = lambda Z: np.clip(Z, -25, 25)
ys = np.arange(2005, 2025); W = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(3000)])
def bt(x, y): s, n = np.bincount(y - 2005, x, 20), np.bincount(y - 2005, minlength=20); z = (W @ s) / np.maximum(W @ n, 1); return x.mean() * 100, *np.percentile(z, [2.5, 97.5]) * 100
def shapes(N, K, col, show=True, sub=None):
    pts = np.linspace(N / 10, N, 10).round().astype(int) - 1; a1, a0 = clip(Z1[:, pts]), clip(Z0[:, pts]); c = km(a1[E1.y <= 2015], K); c = c[np.argsort(-c[:, -1])]; l1, l0 = lab(a1, c), lab(a0, c); out = []
    for k in range(K):
        s = (l1 == k) if sub is None else (l1 == k) & sub; e, z = E1[s], E0[l0 == k]; r = bt(e['x_' + col].to_numpy(), e.y.to_numpy()); r0 = z['x_' + col].mean() * 100; early = e.y <= 2015
        p1, p2 = e['x_' + col][early].mean() * 100, e['x_' + col][~early].mean() * 100; ok = abs(r[0]) >= 1.5 and r[1] * r[2] > 0 and p1 * p2 > 0 and (r[0] - r0) * r[0] > 0
        out.append({'型態中心（÷ATR，第 {:d}/{:d}/{:d} 日）'.format(pts[2] + 1, pts[5] + 1, N): '／'.join(f'{v:+.1f}' for v in c[k][[2, 5, 9]]), '筆數': len(e), '占比%': round(s.mean() * 100 if sub is None else s.sum() / sub.sum() * 100), '到分型日%': round((np.exp(P1[s][:, N - 1]) - 1).mean() * 100, 1), '之後%': round(e[col].mean() * 100, 1), '之後超額': f'{r[0]:+.1f}（{r[1]:+.1f}～{r[2]:+.1f}）', '05–15／16–24': f'{p1:+.1f}／{p2:+.1f}', '對照同型態': round(r0, 1), '≤−20%': round((e[col] <= -.2).mean() * 100, 1), '≥+30%': round((e[col] >= .3).mean() * 100, 1), 'ATR%': round(e.atr.median() * 100, 2), '過': '✓' if ok else ''})
    T = pd.DataFrame(out); 
    if show: print(T.to_string(index=False))
    return l1, c, T
print('\n一、主表：前 20 日分 6 型 → 第 21～60 日'); L, CC, T = shapes(20, 6, 'late')
print('\n   只看訊號日貼高（離 52 週高 ≤5%）'); shapes(20, 6, 'late', sub=E1.nh.to_numpy())
print('\n二、穩健性：之後超額（過標準的型態數）')
for N, col in ((10, 'l10'), (20, 'late'), (40, 'l40')):
    for K in (4, 6, 8): _, _, t_ = shapes(N, K, col, show=False); print(f'前 {N} 日 {K} 型：', ' '.join(s.split('（')[0] for s in t_['之後超額']), '｜過', (t_['過'] == '✓').sum())
print('\n三、「漲多少」和「怎麼漲」分開：前 20 日走勢拆成 漲幅、前段 vs 後段、中間凹凸（標準化，之後超額每 1 標準差的點數；同時控制 ATR）')
def feat(P, D):
    a = D.atr.to_numpy(); e = P[:, 19] / a; h = (P[:, 9] - P[:, 19] / 2) / a; q_ = (P[:, 9] - (P[:, 4] + P[:, 14]) / 2) / a; run = np.maximum.accumulate(np.c_[np.zeros(len(P)), P[:, :20]], 1)[:, 1:]; dd = (P[:, :20] - run).min(1) / a; F = np.c_[e, h, q_, dd, np.log(a)]; F = np.clip((F - F.mean(0)) / F.std(0), -3, 3); return F
for nm, D, P in (('營收新訊號', E1, P1), ('對照', E0, P0)):
    F = feat(P, D); F = F - pd.DataFrame(F).groupby(D.t.to_numpy()).transform('mean').to_numpy(); yv, yr = D.x_late.to_numpy(), D.y.to_numpy() - 2005; G = np.array([F[yr == k].T @ F[yr == k] for k in range(20)]); H = np.array([F[yr == k].T @ yv[yr == k] for k in range(20)]); b = np.linalg.solve(G.sum(0), H.sum(0)); bs = np.array([np.linalg.solve(np.tensordot(w, G, 1), w @ H) for w in W[:1500]]); lo, hi = np.percentile(bs, [2.5, 97.5], 0); e_ = lambda s: np.linalg.solve(G[s].sum(0), H[s].sum(0)) * 100
    print(nm, '；'.join(f'{n} {b[k] * 100:+.2f}（{lo[k] * 100:+.2f}～{hi[k] * 100:+.2f}；{e_(slice(0, 11))[k]:+.1f}／{e_(slice(11, 20))[k]:+.1f}）' for k, n in enumerate(('20 日漲幅', '前段先漲', '中間凸起', '途中回檔淺', '波動'))), f'｜R² {1 - ((yv - F @ b) ** 2).sum() / (yv ** 2).sum():.2%}')
print('\n四、後見之明示範：用完整 60 日分 6 型'); pts = np.arange(5, 61, 6) - 1; a = clip(Z1[:, pts]); c = km(a[E1.y <= 2015], 6); c = c[np.argsort(-c[:, -1])]; F6 = lab(a, c)
for k in range(6): s = F6 == k; print(f'  {"／".join(f"{v:+.1f}" for v in c[k][[2, 5, 9]])}（第 17/35/59 日÷ATR）占 {s.mean():.0%}、60 日 {E1.full[s].mean():+.1%}；第 20 日各型態占比', ' '.join(f'{(L[s] == g).mean():.0%}' for g in range(6)))
print('  最終最強型的機率：全部', f'{(F6 == 0).mean():.0%}', '；第 20 日各型態', ' '.join(f'{(F6[L == g] == 0).mean():.0%}' for g in range(6)))
J = {f'型{k + 1}': [0] + [round(float((np.exp(P1[L == k][:, i - 1]) - 1).mean() * 100), 2) for i in range(4, 61, 4)] for k in range(6)}; print('\nCHART', json.dumps(J, ensure_ascii=False))
