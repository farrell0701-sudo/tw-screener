# 觀察 O-117（奇數）：營收訊號出現後「當月買」vs「下個月買」（近高一律用買進當天看）；營收優勢隨月數的消化曲線。
import sys, io, contextlib, warnings, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
warnings.filterwarnings('ignore')
from data import Base
import wb, engine, full
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init(); um = wb._mask(wb.universe(min_amt_q=0.2)); atr = np.asarray(wb.f('atrp', n=20).a)
d = wb._d(); B = Base(); dates = pd.DatetimeIndex(d.dates); COST = .0077; F50 = wb._fwd(50); odd = d.parity == 1; KM = 12
U, V, R4, DH, WR = np.asarray(B.get('U'), bool), np.asarray(B.get('VALID'), bool), np.asarray(B.get('R4M'), float), np.asarray(B.get('DHC250'), float), np.asarray(B.get('WR50'), float)
rd = [t for t in full.FullSim(engine.load_spec('x_dh5'), B).rd if dates[t] >= pd.Timestamp('2004-12-01')]; rd = [t for t in rd if dates[t] <= pd.Timestamp('2024-10-31')]; n = len(rd)
SG = np.zeros((n, d.N), bool)
for i, t in enumerate(rd):
    j = np.nonzero(U[t] & np.isfinite(R4[t]))[0]
    if len(j) > 50: SG[i, j[R4[t, j] >= np.quantile(R4[t, j], .9)]] = True
SGo = SG & odd; E1 = np.full((n, d.N), np.nan); E50 = E1.copy(); R50 = E1.copy()
for i, t in enumerate(rd):
    if i + 1 < n:
        r = d.Ofill[rd[i + 1] + 1] / d.O[t + 1] - 1; r[d.LUL[t + 1]] = np.nan; E1[i] = r - np.nanmean(r[um[t]])
    if dates[t] <= pd.Timestamp('2024-08-31'): E50[i] = F50[t] - np.nanmean(F50[t, um[t]]); R50[i] = F50[t] - COST
yr = np.array([dates[t].year for t in rd]); near = np.array([V[t] & (DH[t] >= -.05) for t in rd]); wr = np.array([WR[t] < 20 for t in rd]); el = np.array([um[t] | U[t] for t in rd]) & odd
rng = np.random.default_rng(4); WT = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(2000)]); ok = yr >= 2005
def fy(X, m): m = m & np.isfinite(X) & ok[:, None]; y = np.clip(yr - 2005, 0, 19); return np.bincount(y, np.where(m, X, 0).sum(1), 20), np.bincount(y, m.sum(1), 20)
def st(X, a, b=None):
    s, c = fy(X, a); f = lambda k: s[k].sum() / max(c[k].sum(), 1); z = WT @ s / np.maximum(WT @ c, 1); p = [f(slice(0, 20)), f(slice(0, 11)), f(slice(11, 20))]
    if b is not None: s2, c2 = fy(X, b); g = lambda k: s2[k].sum() / max(c2[k].sum(), 1); p = [u - g(k) for u, k in zip(p, (slice(0, 20), slice(0, 11), slice(11, 20)))]; z = z - WT @ s2 / np.maximum(WT @ c2, 1)
    q = np.percentile(z, [2.5, 97.5]) * 100; return f'{p[0] * 100:+.2f} [{q[0]:+.2f}, {q[1]:+.2f}]（{p[1] * 100:+.2f}／{p[2] * 100:+.2f}）'
def tail(m): x = R50[m & np.isfinite(R50) & ok[:, None]]; return f'淨 {x.mean() * 100:+.1f}% 中位 {np.median(x) * 100:+.1f}% 左尾 {(x <= -.2).mean():.1%} 右尾 {(x >= .3).mean():.1%} n={len(x)}'
lag = lambda M, k: np.vstack([np.zeros((k, d.N), bool), M[:-k]]) if k else M
s0, s1 = SGo, lag(SGo, 1); new = s0 & ~lag(SGo, 1); new[0] = False; out = {}
print(f'訊號（營收池，奇數）每月 {SGo[ok].sum(1).mean():.0f} 檔；下月仍在池 {(s1 & s0)[ok].sum() / s1[ok].sum():.0%}；新進占 {new[ok].sum() / s0[ok].sum():.0%}')
for cn, cond in (('近高 ≤5%', near), ('近高 ≤5% 且 W%R50<20（X1 主候選）', near & wr)):
    print(f'\n== {cn}（報酬＝超額點；括號＝2005–15／2016–24）')
    G = {'A 當月買：本月有訊號': s0 & cond, 'B 下月買：上月有訊號（不管本月）': s1 & cond, 'B1 　其中本月仍有訊號': s1 & s0 & cond, 'B2 　其中本月已沒訊號': s1 & ~s0 & cond, 'A 新訊號・當月買': new & cond, 'B 新訊號・下月買': lag(new, 1) & cond, 'B 新訊號・下月買、已沒訊號': lag(new, 1) & ~s0 & cond, '對照：近高、近 6 個月無訊號': el & cond & ~np.any([lag(SGo, k) for k in range(7)], 0)}
    for k, m in G.items(): print(f'{k}｜到換股 {st(E1, m)}｜50 日 {st(E50, m)}｜{tail(m)}｜每月 {m[ok].sum(1).mean():.1f} 檔')
    for nm, a, b in (('B − A', 'B 下月買：上月有訊號（不管本月）', 'A 當月買：本月有訊號'), ('新訊號 B − A', 'B 新訊號・下月買', 'A 新訊號・當月買'), ('B2 − 對照', 'B2 　其中本月已沒訊號', '對照：近高、近 6 個月無訊號'), ('B2 − A', 'B2 　其中本月已沒訊號', 'A 當月買：本月有訊號')): print('  ', nm, '到換股', st(E1, G[a], G[b]), '50 日', st(E50, G[a], G[b]))
print('\n同一批新訊號的四種走法（近高 ≤5%；s＝訊號月、s+1＝下月）'); n1, nn = new, np.vstack([near[1:], np.zeros((1, d.N), bool)]); E50n = np.vstack([E50[1:], np.full((1, d.N), np.nan)])
for nm, m in (('當月貼高、下月仍貼高', n1 & near & nn), ('當月貼高、下月已離高', n1 & near & ~nn), ('當月離高、下月轉貼高', n1 & ~near & nn), ('兩月都離高', n1 & ~near & ~nn)): print(f'{nm}：{m[ok].sum()} 筆，等待那個月 {st(E1, m)}；下月買進後 50 日 {st(E50n, m)}')
print('\n消化曲線：訊號後第 k 個月（0＝當月買的第一個月）的單月超額'); C = []
for k in range(KM + 1):
    m = lag(SGo, k); a, b, c, e = m, m & near, m & near & ~np.any([lag(SGo, q) for q in range(k)], 0) if k else m & near, lag(new, k); row = dict(k=k)
    for nm, x in (('全部', a), ('貼高', b), ('貼高且之後沒再出現', c), ('新訊號', e), ('新訊號貼高', e & near)): z = st(E1, x); row[nm] = z; row['n' + nm] = int((x & np.isfinite(E1))[ok].sum())
    C.append(row); print(k, {q: v for q, v in row.items() if q != 'k'})
print('對照 貼高無訊號 單月', st(E1, el & near & ~np.any([lag(SGo, q) for q in range(7)], 0)))
