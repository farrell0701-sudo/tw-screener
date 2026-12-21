# 觀察 O-099（奇數）：階梯內 10／20 日均線下彎（5 日斜率 < 0；另 1 日）的訊號表現；控制價差格、距 50 日高
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
import wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); um = wb._mask(wb.universe(min_amt_q=0.2)); dates = pd.DatetimeIndex(d.dates); C = d.C
def per_valid(fn):
    out = np.full(C.shape, np.nan)
    for j in range(C.shape[1]):
        ix = np.nonzero(np.isfinite(C[:, j]))[0]
        if len(ix) < 30: continue
        out[ix, j] = fn(pd.Series(C[ix, j])).to_numpy()
    return out
S = {}
for n in (10, 20):
    for k in (5, 1):
        S[(n, k)] = per_valid(lambda s, n=n, k=k: s.rolling(n).mean() / s.rolling(n).mean().shift(k) - 1)
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
SI = np.digitize(np.nan_to_num(SP, nan=-99), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP, nan=99), [1.80, 2.50, 3.24, 4.26])
CELL = np.full(C.shape, '', dtype=object); STAIR = np.zeros(C.shape, bool)
for a, b in [(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)]:
    m = (SI == a) & (AI == b); STAIR |= m; CELL[m] = f'價差{["","","","","5–10","10–20","20–30"][a]}%・V{b + 1}'
Cf = pd.DataFrame(C).ffill().to_numpy(); DH = Cf / pd.DataFrame(Cf).rolling(50, min_periods=40).max().to_numpy() - 1
F50 = wb._fwd(50); Bm = np.nanmean(np.where(um, F50, np.nan), 1)
rows = []
for t in wb._sample_idx('2005-01-01', '2024-08-31', 'M'):
    js = np.nonzero((d.parity == 1) & um[t] & np.isfinite(F50[t]) & np.isfinite(SP[t]))[0]
    for j in js:
        rows.append((t, j, STAIR[t, j], CELL[t, j], DH[t, j], S[(10, 5)][t, j], S[(20, 5)][t, j], S[(10, 1)][t, j], S[(20, 1)][t, j], F50[t, j] - Bm[t], F50[t, j] - .0077))
D = pd.DataFrame(rows, columns=['t', 'j', 'stair', 'cell', 'dh', 's10', 's20', 's10d', 's20d', 'x50', 'r50']).dropna(subset=['s10', 's20'])
D['yr'] = dates[D.t].year; D['期'] = np.where(D.yr <= 2015, '2005–15', '2016–24')
D['ltail'] = (D.r50 <= -.2).astype(float); D['rtail'] = (D.r50 >= .3).astype(float)
def grp(a, b): return np.select([(a >= 0) & (b >= 0), (a < 0) & (b >= 0), (a >= 0) & (b < 0)], ['兩條都上彎', '只有10日下彎', '只有20日下彎'], '兩條都下彎')
rng = np.random.default_rng(3)
def ci(X, g1, g0='兩條都上彎', col='g'):
    ys = X.yr.unique(); by = {y: X[X.yr == y] for y in ys}; bs = []
    for _ in range(400):
        x = pd.concat([by[y] for y in rng.choice(ys, len(ys))]); bs.append(x[x[col] == g1].x50.mean() - x[x[col] == g0].x50.mean())
    return np.nanquantile(bs, [.025, .975])
ORD = ['兩條都上彎', '只有10日下彎', '只有20日下彎', '兩條都下彎']
out = ['# O-099 階梯內 10／20 日均線下彎（奇數、每月第一個交易日、2005-01～2024-08、隔日開盤、50 日；超額＝減股池等權；左尾 ≤−20%、右尾 ≥+30%）\n',
       '下彎＝均線比 k 日前低（k＝5 主；k＝1＝今天比昨天低）。\n']
for (a, b, nm) in (('s10', 's20', '5 日斜率'), ('s10d', 's20d', '1 日斜率')):
    D['g'] = grp(D[a], D[b]); St = D[D.stair]
    def tab(X):
        t = X.groupby('g').agg(筆數=('x50', 'size'), 占比=('x50', lambda s: len(s) / len(X)), 超額=('x50', 'mean'), 中位淨=('r50', 'median'), 左尾=('ltail', 'mean'), 右尾=('rtail', 'mean'), 距50高中位=('dh', 'median')).reindex(ORD)
        for g in ORD[1:]:
            if (X.g == g).sum() >= 30:
                lo, hi = ci(X, g); t.loc[g, '差 vs 都上彎'] = f'{t.loc[g, "超額"] - t.loc["兩條都上彎", "超額"]:+.2%}（{lo:+.1%}～{hi:+.1%}）'
        return t
    out.append(f'\n# {nm}\n## 階梯內（{len(St):,} 筆）\n' + tab(St).to_markdown(floatfmt='.3f'))
    pv = St.pivot_table(index='g', columns='期', values='x50', aggfunc='mean').reindex(ORD); pn = St.pivot_table(index='g', columns='期', values='x50', aggfunc='size').reindex(ORD)
    out.append('\n兩期超額（筆數）：\n' + pd.concat([pv.round(4), pn.add_prefix('n ')], axis=1).to_markdown())
    out.append('\n## 對照：階梯外\n' + tab(D[~D.stair]).to_markdown(floatfmt='.3f'))
    if nm == '5 日斜率':
        cl = St.pivot_table(index='cell', columns='g', values='x50', aggfunc='mean')[ORD]; cn = St.pivot_table(index='cell', columns='g', values='x50', aggfunc='size')[ORD]
        out.append('\n## 階梯各格 × 均線狀態：超額\n' + cl.to_markdown(floatfmt='+.3f') + '\n\n筆數\n' + cn.to_markdown())
        lt = St.pivot_table(index='cell', columns='g', values='ltail', aggfunc='mean')[ORD]
        out.append('\n左尾\n' + lt.to_markdown(floatfmt='.3f'))
        St = St.copy(); St['dq'] = pd.qcut(St.dh.rank(method='first'), 3, labels=['離高遠', '中', '貼近高點'])
        dd = St.pivot_table(index='dq', columns='g', values='x50', aggfunc='mean', observed=True)[ORD]; dn = St.pivot_table(index='dq', columns='g', values='x50', aggfunc='size', observed=True)[ORD]
        out.append('\n## 控制距 50 日高（階梯內三分位）：超額\n' + dd.to_markdown(floatfmt='+.3f') + '\n\n筆數\n' + dn.to_markdown())
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_階梯均線下彎.md', 'w').write(txt)
