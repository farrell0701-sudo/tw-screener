# 觀察 O-101（奇數）：O-100 第二角度——T2 候選池（RankSim x1 的 RK 有值＝候選，不只實際買到）依 10／20 日均線方向的 50 日報酬
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
from data import Base
import engine, wb
from rank import RankSim
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); B = Base(); assert list(B.keys) == list(d.keys); dates = pd.DatetimeIndex(d.dates); C = d.C
def per_valid(fn):
    out = np.full(C.shape, np.nan)
    for j in range(C.shape[1]):
        ix = np.nonzero(np.isfinite(C[:, j]))[0]
        if len(ix) < 30: continue
        out[ix, j] = fn(pd.Series(C[ix, j])).to_numpy()
    return out
S = {(n, k): per_valid(lambda s, n=n, k=k: s.rolling(n).mean() / s.rolling(n).mean().shift(k) - 1) for n in (10, 20) for k in (1, 5)}
Cf = pd.DataFrame(C).ffill().to_numpy(); DH = Cf / pd.DataFrame(Cf).rolling(50, min_periods=40).max().to_numpy() - 1
s2 = RankSim(engine.load_spec('x1'), B); RKv = np.asarray(s2.RK, np.float64)
um = wb._mask(wb.universe(min_amt_q=0.2)); F50 = wb._fwd(50); Bm = np.nanmean(np.where(um, F50, np.nan), 1)
rows = []
for t in wb._sample_idx('2005-01-01', '2024-08-31', 'M'):
    js = np.nonzero(np.isfinite(RKv[t]) & (d.parity == 1) & np.isfinite(F50[t]))[0]
    if len(js) == 0: continue
    rk = pd.Series(RKv[t, js]).rank(ascending=True, pct=True).to_numpy()   # RKX：1＝最好；排名百分位小＝前段（2026-12-22 更正方向）
    for j, r in zip(js, rk):
        rows.append((t, j, r, DH[t, j], S[(10, 5)][t, j], S[(20, 5)][t, j], S[(10, 1)][t, j], S[(20, 1)][t, j], F50[t, j] - Bm[t], F50[t, j] - .0077))
D = pd.DataFrame(rows, columns=['t', 'j', 'rk', 'dh', 'a5', 'b5', 'a1', 'b1', 'x50', 'r50']).dropna()
D['yr'] = dates[D.t].year; D['期'] = np.where(D.yr <= 2015, '2005–15', '2016–24')
D['ltail'] = (D.r50 <= -.2).astype(float); D['rtail'] = (D.r50 >= .3).astype(float)
ORD = ['都上彎', '只有10日下彎', '只有20日下彎', '都下彎']
def grp(a, b): return np.select([(a >= 0) & (b >= 0), (a < 0) & (b >= 0), (a >= 0) & (b < 0)], ORD[:3], ORD[3])
rng = np.random.default_rng(21)
def ci(X, g1, g0='都上彎'):
    ys = X.yr.unique(); by = {y: X[X.yr == y] for y in ys}; bs = []
    for _ in range(400):
        z = pd.concat([by[y] for y in rng.choice(ys, len(ys))]); bs.append(z[z.g == g1].x50.mean() - z[z.g == g0].x50.mean())
    return np.nanquantile(bs, [.025, .975])
out = [f'# O-101 T2 候選池（x1 設定，RK 有值）× 10／20 日均線方向（奇數、每月第一個交易日、2005-01～2024-08、隔日開盤、50 日；超額＝減股池等權；左尾 ≤−20%、右尾 ≥+30%）\n',
       f'候選池共 {len(D):,} 筆（每月平均 {D.groupby("t").size().mean():.0f} 檔），超額 {D.x50.mean():+.2%}、左尾 {D.ltail.mean():.1%}、右尾 {D.rtail.mean():.1%}。\n']
for a, b, k in (('a5', 'b5', 5), ('a1', 'b1', 1)):
    D['g'] = grp(D[a], D[b])
    t = D.groupby('g').agg(筆數=('x50', 'size'), 占比=('x50', lambda s: len(s) / len(D)), 超額=('x50', 'mean'), 中位淨=('r50', 'median'), 左尾=('ltail', 'mean'), 右尾=('rtail', 'mean'),
                           距50高中位=('dh', 'median'), 排名百分位中位=('rk', 'median')).reindex(ORD)
    for g in ORD[1:]:
        lo, hi = ci(D, g); t.loc[g, '差 vs 都上彎'] = f'{t.loc[g, "超額"] - t.loc["都上彎", "超額"]:+.2%}（{lo:+.1%}～{hi:+.1%}）'
    pv = D.pivot_table(index='g', columns='期', values='x50', aggfunc='mean').reindex(ORD)
    out.append(f'\n## 均線比 {k} 天前\n' + t.to_markdown(floatfmt='.3f') + '\n\n兩期超額：\n' + pv.to_markdown(floatfmt='+.3f'))
    X = D.copy(); X['dq'] = pd.qcut(X.dh.rank(method='first'), 3, labels=['離高遠', '中', '貼近高點'])
    out.append('\n控制距 50 日高（三分位）：超額\n' + X.pivot_table(index='dq', columns='g', values='x50', aggfunc='mean', observed=True)[ORD].to_markdown(floatfmt='+.3f')
               + '\n\n筆數\n' + X.pivot_table(index='dq', columns='g', values='x50', aggfunc='size', observed=True)[ORD].to_markdown())
    X['rq'] = pd.cut(X.rk, [0, .2, .5, 1.0001], labels=['前 20%', '20–50%', '後 50%'])
    out.append('\n依 T2 排名（候選池內百分位）：超額\n' + X.pivot_table(index='rq', columns='g', values='x50', aggfunc='mean', observed=True)[ORD].to_markdown(floatfmt='+.3f')
               + '\n\n筆數\n' + X.pivot_table(index='rq', columns='g', values='x50', aggfunc='size', observed=True)[ORD].to_markdown())
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_T2候選均線.md', 'w').write(txt)
