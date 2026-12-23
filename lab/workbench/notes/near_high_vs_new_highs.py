# 觀察 O-115（奇數）：貼近高點 vs 持續創高，在階梯池與營收池的 50 日表現。
import sys, io, contextlib, warnings, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
warnings.filterwarnings('ignore')
from data import Base
import wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init(); um = wb._mask(wb.universe(min_amt_q=0.2)); atr = np.asarray(wb.f('atrp', n=20).a); r20 = np.asarray(wb.f('ret', n=20).a); dh = np.asarray(wb.f('dist_high', n=250).a)
d = wb._d(); B = Base(); dates = pd.DatetimeIndex(d.dates); F50, F20 = wb._fwd(50), wb._fwd(20); COST = .0077; C = d.C
nh = np.where(np.isfinite(dh), (dh >= -1e-6).astype(np.float32), np.nan); cnt = np.asarray(wb._roll(nh, lambda s: s.rolling(20).sum()))      # 近 20 根有效 K 棒創 250 日收盤新高的天數
e = lambda a: pd.DataFrame(C).ewm(span=a, adjust=False).mean().to_numpy(); e200 = e(200); SP = np.where(np.isfinite(C).cumsum(0) >= 200, (e(12) - e200) / e200 * 100, np.nan); AP = atr * 100
QT = np.isfinite(SP) & np.isfinite(AP) & (((SP >= 10) & (AP < 2.5)) | ((SP >= 30) & (SP < 50) & (AP >= 2.5) & (AP < 4.26)))
U, V, R4 = np.asarray(B.get('U'), bool), np.asarray(B.get('VALID'), bool), np.asarray(B.get('R4M'), float); odd = d.parity == 1; ti = wb._sample_idx('2005-01-01', '2024-08-31', 'M11'); rows = []
for t in ti:
    j = np.nonzero(U[t] & np.isfinite(R4[t]))[0]; rv = np.zeros(d.N, bool)
    if len(j) > 50: rv[j[R4[t, j] >= np.quantile(R4[t, j], .9)]] = True
    b50, b20 = np.nanmean(F50[t, um[t]]), np.nanmean(F20[t, um[t]])
    for nm, m in (('階梯池', um[t] & QT[t] & V[t]), ('營收池', rv & V[t] & odd), ('全部股票', um[t] & V[t])):
        k = np.nonzero(m & np.isfinite(F50[t]) & np.isfinite(dh[t]) & np.isfinite(cnt[t]))[0]
        if len(k): rows.append(pd.DataFrame({'pool': nm, 't': t, 'j': k, 'r': F50[t, k] - COST, 'e': F50[t, k] - b50, 'e20': F20[t, k] - b20, 'dh': dh[t, k], 'c': cnt[t, k], 'atr': atr[t, k], 'r20': r20[t, k]}))
D = pd.concat(rows, ignore_index=True); D['yr'] = dates[D.t].year; D['x'] = D.e - D.groupby(['pool', 't']).e.transform('mean')
rng = np.random.default_rng(4); WT = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(2000)])
def st(T, c, h, l=None):
    y, v = T.yr.to_numpy() - 2005, T[c].to_numpy(float); f = lambda m: (np.bincount(y[m], v[m], 20), np.bincount(y[m], minlength=20)); a, na = f(h); p = a.sum() / na.sum(); z = WT @ a / np.maximum(WT @ na, 1)
    if l is not None: b, nb = f(l); p -= b.sum() / nb.sum(); z = z - WT @ b / np.maximum(WT @ nb, 1)
    return [round(float(q) * 100, 2) for q in (p, *np.percentile(z, [2.5, 97.5]))]
def era(T, c, h, l=None): return [round(float(T[c][h & k].mean() - (T[c][l & k].mean() if l is not None else 0)) * 100, 2) for k in ((T.yr <= 2015).to_numpy(), (T.yr > 2015).to_numpy())]
def line(T, m, n): v = T[m]; return {'組': n, '筆': int(m.sum()), '占': f'{m.mean():.0%}', '淨': round(v.r.mean() * 100, 1), '中位': round(v.r.median() * 100, 1), '超額': st(T, 'e', m), '超額兩期': era(T, 'e', m), '同池同日': st(T, 'x', m), '超額20日': round(v.e20.mean() * 100, 2), '左尾': round((v.r <= -.2).mean() * 100, 1), '右尾': round((v.r >= .3).mean() * 100, 1), 'ATR%': round(v.atr.median() * 100, 1), '前20日': round(v.r20.median() * 100, 1)}
out = {}
for pn in ('階梯池', '營收池', '全部股票'):
    T = D[D.pool == pn].reset_index(drop=True); h, c = T.dh.to_numpy(), T.c.to_numpy(); near = h >= -.05; mt = T.t.nunique(); print(f'\n== {pn}：{len(T):,} 筆、{mt} 個月、每月 {len(T) / mt:.0f} 檔')
    A = [('只貼高（20 日沒創高）', near & (c == 0)), ('貼高・偶爾創高 1–3 天', near & (c >= 1) & (c <= 3)), ('貼高・持續創高 ≥4 天', near & (c >= 4)), ('離高 5–15%', (h < -.05) & (h >= -.15)), ('離高 >15%', h < -.15)]
    Q = [line(T, m, n) for n, m in A]; print(pd.DataFrame(Q).to_string(index=False)); a, b = A[2][1], A[0][1]; print('持續 − 只貼高：50 日', st(T, 'x', a, b), era(T, 'x', a, b), '20 日超額差', round((T.e20[a].mean() - T.e20[b].mean()) * 100, 2)); print('持續 − 偶爾', st(T, 'x', a, A[1][1]), era(T, 'x', a, A[1][1])); print('貼高 − 離高 5–15%', st(T, 'x', near, A[3][1]), era(T, 'x', near, A[3][1]))
    K = [line(T, m, n) for n, m in (('創高當天 0%', h >= -1e-6), ('0–2%', (h < -1e-6) & (h >= -.02)), ('2–5%', (h < -.02) & (h >= -.05)), ('5–10%', (h < -.05) & (h >= -.10)), ('10–15%', (h < -.10) & (h >= -.15)), ('15–25%', (h < -.15) & (h >= -.25)), ('>25%', h < -.25)) if m.sum() >= 30]; N = [line(T, near & m, n) for n, m in (('0', c == 0), ('1', c == 1), ('2–3', (c >= 2) & (c <= 3)), ('4–6', (c >= 4) & (c <= 6)), ('7+', c >= 7)) if (near & m).sum() >= 30]
    kc = ['組', '筆', '超額', '超額兩期', '左尾', '右尾', 'ATR%']; print('離高 %：'); print(pd.DataFrame(K)[kc].to_string(index=False)); print('貼高內，20 日創高天數：'); print(pd.DataFrame(N)[kc].to_string(index=False)); out[pn] = dict(A=Q, K=K, N=N)
    # 控制波動（同池內 ATR 三分位）
    q = np.ceil(T[near].groupby('t').atr.rank(pct=True) * 3 - 1e-9).reindex(T.index).to_numpy(); print('控制波動（同日 ATR 三等分）持續 − 只貼高：', [st(T, 'x', a & (q == i), b & (q == i)) if min((a & (q == i)).sum(), (b & (q == i)).sum()) > 50 else None for i in (1, 2, 3)])
P, R = (D[D.pool == n].set_index(['t', 'j']).index for n in ('階梯池', '營收池')); I = P.intersection(R); print(f'\n重疊：階梯池中 {len(I) / len(P):.0%} 在營收池、營收池中 {len(I) / len(R):.0%} 在階梯池')
Z = D[D.pool == '階梯池'].set_index(['t', 'j']); z = Z.loc[I]; w = Z.drop(I); n_ = lambda q: {'貼高': round(q[q.dh >= -.05].e.mean() * 100, 1), '持續': round(q[(q.dh >= -.05) & (q.c >= 4)].e.mean() * 100, 1), '只貼高': round(q[(q.dh >= -.05) & (q.c == 0)].e.mean() * 100, 1), '筆': len(q)}; print('階梯且營收', n_(z), '；階梯非營收', n_(w))
if len(sys.argv) > 1: Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False, default=float))
