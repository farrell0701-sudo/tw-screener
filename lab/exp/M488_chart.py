# M-488 圖的資料（使用者要看線圖）：近高檔數、股池報酬、策略報酬。只輸出彙總序列到 repo 之外（引數 1＝輸出路徑），不入庫。
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import M487
M487.main(); X, F, PO, ST = M487.main.ctx, M487.main.full, M487.main.pools, M487.main.strs; d, Cf, mi = X['d'], X['Cf'], X['mi']
a, e = int(d.searchsorted(pd.Timestamp('2005-02-01'))), int(d.searchsorted(pd.Timestamp('2024-11-22'), 'right')); R = np.arange(a, e); O = {'date': d[R].strftime('%Y-%m-%d')}
dd = pd.Series(d, index=d); q_ = dd[dd.dt.day > 10]; RD = [t for t in (d.get_loc(x) for x in q_.groupby(q_.dt.to_period('M')).min()) if a <= t < e - 1]
nav = lambda s: np.round(s[R] / s[a] * 100, 2)
def fwd(s): return [round((s[t + 21] / s[t + 1] - 1) * 100, 2) if t + 21 < e else '' for t in R]
O['mk'], O['mk_f'] = nav(mi), fwd(mi)
for k, (pn, M) in zip('TQR', PO.items()):
    cnt, sz = F[pn]['cnt'], F[pn]['sz']; S = np.where(sz >= 10, cnt / np.maximum(sz, 1), 0.0); L = pd.Series(S).rolling(250, min_periods=200).rank(pct=True).to_numpy(); dl = np.r_[np.full(10, np.nan), S[10:] - S[:-10]]
    NH = np.asarray(M487.main.nh)
    def monthly(Z):                                        # 每月換股日 t 收盤的成員等權，t+1 收盤買進持有到下次換股；未扣成本；沒有成員＝現金
        v = np.ones(len(d)); cur = 1.0
        for u, t in enumerate(RD):
            s0, s1 = t + 1, (RD[u + 1] + 1 if u + 1 < len(RD) else e - 1); j = Z[t]
            v[s0:s1 + 1] = cur * (np.nanmean(Cf[s0:s1 + 1, j] / Cf[s0, j], 1) if j.any() else 1.0); cur = v[s1]
        return v
    pm, nm_ = monthly(M), monthly(M & NH)
    cut = np.quantile(S[X['idx']][X['ex']], .2)              # 低檔＝250 日排名最低 20%，或占比 ≤ 2005–15 最低 1/5（見 M488_check2）
    O[k + '_n'] = cnt[R]; O[k + '_z'] = sz[R]
    O[k + '_s'] = [('L' if L[t] <= .2 or S[t] <= cut else 'H' if L[t] >= .8 else 'M') + ('u' if dl[t] > 0 else 'd') for t in R]       # 水準＋10 日變化
    O[k + '_p'] = nav(pm); TG = F[pn]['TG']; f = np.full(len(d), np.nan); f[X['idx']] = TG['整體股池']; O[k + '_p_f'] = ['' if not np.isfinite(v) else round(v * 100, 2) for v in f[R]]
    st = ST[pn] or {'近高股': nm_}
    for i, (nm, s) in enumerate(st.items()): O[f'{k}_a{i}'] = nav(s); O[f'{k}_a{i}_f'] = fwd(s)
D = pd.DataFrame(O); D.to_csv(sys.argv[1], index=False); print(D.shape, D.iloc[-1].to_dict())
