# 共用面板：O-148～O-150（奇數）。每月換股日 × 可交易池；特徵只用當日已知；結果＝隔日開盤 → 下次換股隔日開盤（m）、50 日（r50），皆減同日奇數可交易池平均。
import sys, io, glob, contextlib
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
from M494 import setup
d, B, X, dt, SUR, wb = setup(); T9 = int(dt.searchsorted(pd.Timestamp('2024-11-24'), side='right')) - 1; odd = np.asarray(d.parity) == 1; U, R4, DH, WR = np.asarray(B.get('U'), bool), np.asarray(B.get('R4M'), float), np.asarray(B.get('DHC250'), float), np.asarray(B.get('WR50'), float); Cf, OA, V = np.asarray(X.Cf, float), np.asarray(X.OA, float), np.asarray(X.V, bool)
F50 = wb._fwd(50); q_ = lambda nm_, **k: np.asarray(wb.f(nm_, **k).a, float)
with contextlib.redirect_stdout(io.StringIO()): ATR, AMT, TLD, Y1, Y3 = q_('atrp', n=20), q_('amt', n=20), q_('tld'), q_('rev_yoy', m=1), q_('rev_yoy', m=3); RET = {n: q_('ret', n=n) for n in (20, 60, 120, 250)}
_f = glob.glob('/home/claude/tw-data-v1.1.1/staged/TaiwanStockIndustryChain/**/*.parquet', recursive=True); IC_ = pd.concat(map(pd.read_parquet, _f)); sid = pd.Series(B.P['meta'].stock_id.astype(str).to_numpy()); G = {}
for lv in ('sub_industry', 'industry'):
    M = np.zeros((IC_[lv].nunique(), d.N), np.float32); col = {k: i for i, k in enumerate(sorted(IC_[lv].astype(str).unique()))}
    for s, g in zip(IC_.stock_id.astype(str), IC_[lv].astype(str)): M[col[g], np.nonzero((sid == s).to_numpy())[0]] = 1
    G[lv] = M
def peer(v, m, lv, lo=4, hi=80):
    """同族群（扣自己）平均；v＝全部股票當日值、m＝可用遮罩；多個族群時取平均。"""
    M = G[lv] * m; n = M.sum(1, keepdims=True); s = (M * np.nan_to_num(v)).sum(1, keepdims=True); ok = (n >= lo) & (n <= hi); a = np.where(ok & (G[lv] > 0), (s - np.nan_to_num(v) * m) / np.maximum(n - m, 1), 0); k = (ok & (G[lv] > 0)).sum(0); return np.where(k > 0, a.sum(0) / np.maximum(k, 1), np.nan)
rk = lambda v: pd.Series(v).rank(pct=True).to_numpy(); RD = [t for t in X.rd if dt[t] >= pd.Timestamp('2004-06-01')]; rows = []
for i in range(4, len(RD) - 1):
    t, u = RD[i], RD[i + 1]
    if dt[t] < pd.Timestamp('2005-01-01') or t + 51 > T9 or u + 1 > T9: continue
    q = int(dt.searchsorted(pd.Timestamp(dt[t].year, dt[t].month, 1), side='right')) - 1; j = np.nonzero(U[t] & odd & np.isfinite(F50[t]) & np.isfinite(SUR[t]) & (OA[t + 1] > 0) & V[t + 1])[0]; allm = U[t] & np.isfinite(SUR[t]); S = [SUR[RD[i - k]] for k in range(4)]; P = [np.where(U[RD[i - k]] & np.isfinite(S[k]), pd.Series(np.where(U[RD[i - k]], S[k], np.nan)).rank(pct=True), np.nan) for k in range(4)]; top4 = np.nanquantile(R4[t][U[t]], .9); ann = Cf[t] / Cf[q] - 1; pre = {n: Cf[q] / Cf[q - n] - 1 for n in (20, 60)}
    D = pd.DataFrame(dict(t=t, y=dt[t].year, j=j, m=np.where(OA[u + 1, j] > 0, OA[u + 1, j], Cf[u, j]) / OA[t + 1, j] - 1, r50=F50[t, j], sur=S[0][j], p0=P[0][j], p1=P[1][j], p2=P[2][j], p3=P[3][j], np1=np.where(np.isfinite(SUR[u, j]), pd.Series(np.where(U[u], SUR[u], np.nan)).rank(pct=True).to_numpy()[j], np.nan), y1=Y1[t, j], y1a=Y1[RD[i - 1], j], y1b=Y1[RD[i - 2], j], y3=Y3[t, j], y3a=Y3[RD[i - 3], j], r4=R4[t, j], pool=R4[t, j] >= top4, dh=DH[t, j], wr=WR[t, j], atr=ATR[t, j], amt=AMT[t, j], tld=TLD[t, j], ann=ann[j], pre20=pre[20][j], pre60=pre[60][j], **{f'ret{n}': RET[n][t, j] for n in RET}))
    for lv, nm in (('sub_industry', 's'), ('industry', 'i')): D[f'ps_{nm}'] = peer(np.where(allm, P[0], np.nan), allm.astype(np.float32), lv, hi=80 if nm == 's' else 400)[j]; D[f'pa_{nm}'] = peer(np.clip(ann, -.3, .5), (U[t] & np.isfinite(ann)).astype(np.float32), lv, hi=80 if nm == 's' else 400)[j]; D[f'pm_{nm}'] = peer(np.clip(RET[60][t], -.6, 1.5), (U[t] & np.isfinite(RET[60][t])).astype(np.float32), lv, hi=80 if nm == 's' else 400)[j]
    x = X.lists(t); D['x1'] = D.j.isin(x); rows.append(D)
A = pd.concat(rows, ignore_index=True); 
for c in ('m', 'r50'): A['e_' + c] = A[c] - A.groupby('t')[c].transform('mean')
rng = np.random.default_rng(12); W = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(3000)])
def bs(v, y):
    """v：每期一個值；按年抽樣。"""
    v = np.asarray(v, float); y = np.asarray(y); k = np.isfinite(v); v, y = v[k], y[k] - 2005; s, n = np.bincount(y, v, 20), np.bincount(y, minlength=20); z = W @ s / np.maximum(W @ n, 1); return v.mean(), *np.percentile(z, [2.5, 97.5]), v[y <= 10].mean(), v[y > 10].mean()
fm = lambda b, k=100, n=1: f'{b[0] * k:+.{n}f}（{b[1] * k:+.{n}f}～{b[2] * k:+.{n}f}；{b[3] * k:+.{n}f}／{b[4] * k:+.{n}f}）'
def gm(mask, c): return A[mask].groupby('t')[c].mean()                      # 每期等權
def dif(a, b, c): z = (gm(a, c) - gm(b, c)).dropna(); return bs(z, dt[z.index].year)
def one(a, c): z = gm(a, c); return bs(z, dt[z.index].year)
if __name__ == '__main__': print(A.shape, A.t.nunique(), A.groupby('t').size().mean()); print(A.isna().mean().round(3).to_dict())
