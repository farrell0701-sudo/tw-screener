# 觀察（觀察期，奇數代碼，後見之明）：T_ld 曾 ≥6 的趨勢，自前 250 日最低點到後 250 日最高點的座標（價差％ × ATR％）移動
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
um = wb._mask(wb.universe(min_amt_q=0.2)); C = d.C; TL = np.asarray(wb.f('tld').a, np.float64)
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); LAST = np.searchsorted(d.dates, pd.Timestamp('2024-11-24'), 'right') - 1
W = 250; rows = []; paths = []
for j in np.nonzero(d.parity == 1)[0]:
    armed, blockto = False, -1
    for t in range(T):
        x = TL[t, j]
        if not np.isfinite(x): continue
        if x <= 2: armed = True; continue
        if not (armed and x >= 6): continue
        armed = False
        if t <= blockto or t < BEG or t + W > LAST or not um[t, j]: continue
        lo0 = max(0, t - W); c = C[lo0:t + 1, j]
        if np.isfinite(c).sum() < 200: continue
        s = lo0 + int(np.nanargmin(c)); f = C[t:t + W + 1, j]; e = t + int(np.nanargmax(f))
        if not np.isfinite(SP[s, j]): continue
        blockto = e
        sp, ap = SP[s:e + 1, j], AP[s:e + 1, j]
        rows.append(dict(j=j, s=s, t=t, e=e, 低到事件=C[t, j] / C[s, j] - 1, 事件到高=C[e, j] / C[t, j] - 1, 低到高=C[e, j] / C[s, j] - 1,
                         低到事件日=t - s, 事件到高日=e - t, sp_s=sp[0], ap_s=ap[0], sp_t=SP[t, j], ap_t=AP[t, j], sp_e=sp[-1], ap_e=ap[-1]))
        paths.append((sp, ap))
E = pd.DataFrame(rows); E['date'] = d.dates[E.t]
E.to_pickle('/home/claude/tw-screener/lab/cache/trend_path.pkl'); pd.to_pickle(paths, '/home/claude/tw-screener/lab/cache/trend_path_paths.pkl')
print(len(E)); print(E.describe().T[['50%', '25%', '75%']].round(3))
