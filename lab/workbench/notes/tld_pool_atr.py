# 觀察（奇數）：①T2／T1 候選池依 ATR% 分段、加 ATR 上限 ②加權擴大階梯 ③高波動×營收候選能否在更低點買
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab'); sys.path.insert(0, '..')
for p in ('kit', 'core', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd, wb, os
from data import Base
import engine
from rank import RankSim
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; um = wb._mask(wb.universe(min_amt_q=0.2)); T = d.T
B = Base()
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
R4 = np.asarray(wb.f('rev_high', m=3, lookback=24).a, np.float64)
F = {h: wb._fwd(h) for h in (20, 60)}; Bm = {h: np.nanmean(np.where(um, F[h], np.nan), 1) for h in F}
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); odd = d.parity == 1
def agg(g): return pd.Series({'筆數': len(g), '每月檔數': g.groupby('t').size().mean(), '60日超額': g.x60.mean(), '左尾≤−20%': (g.r60 <= -.2).mean(), '右尾≥+30%': (g.r60 >= .3).mean(),
                              '2005–15': g[g.期 == '2005–15'].x60.mean(), '2016–24': g[g.期 == '2016–24'].x60.mean()})
out = []
VB = [1.8, 2.5, 3.24, 4.26]; VL = ['V1', 'V2', 'V3', 'V4', 'V5']
for nm, spec in (('T2', 'x1'), ('T1', 'v41')):
    S = RankSim(engine.load_spec(spec), B); RK = S.RK; rows = []
    for t in idx:
        if S.block[t]: continue
        js = np.nonzero(np.isfinite(RK[t]) & odd & np.isfinite(F[60][t]))[0]
        if not len(js): continue
        rr = pd.Series(RK[t, js]).rank().to_numpy()
        for n, j in enumerate(js): rows.append((t, j, AP[t, j], SP[t, j], rr[n], F[60][t, j] - Bm[60][t], F[60][t, j] - .0077, R4[t, j]))
    D = pd.DataFrame(rows, columns=['t', 'j', 'ap', 'sp', 'rk', 'x60', 'r60', 'r4']); D['date'] = d.dates[D.t]; D['期'] = np.where(D.date < '2016-01-01', '2005–15', '2016–24')
    D['V'] = [VL[i] for i in np.digitize(D.ap.fillna(9), VB)]
    out.append(f'\n# ① {nm} 候選池（每月第一個交易日、未被大盤閘門擋、奇數；候選＝排名非空）\n## 依 ATR% 分段\n' + D.groupby('V').apply(agg).to_markdown(floatfmt='.3f'))
    cap = []
    for c in (2.5, 3.24, 4.26, 99):
        g = D[D.ap < c]; cap.append(dict(ATR上限=c if c < 99 else '無', **agg(g).to_dict(), 被剔除者60日=D[D.ap >= c].x60.mean() if c < 99 else np.nan, 被剔除者左尾=(D[D.ap >= c].r60 <= -.2).mean() if c < 99 else np.nan))
    out.append(f'\n## {nm} 候選池加 ATR 上限\n' + pd.DataFrame(cap).to_markdown(index=False, floatfmt='.3f'))
    top = D[D.rk <= 6] if nm == 'T2' else D[D.rk <= 4]
    out.append(f'\n## {nm} 排名前 {6 if nm == "T2" else 4}（接近實際會買的）依 ATR%\n' + top.groupby('V').apply(agg).to_markdown(floatfmt='.3f'))
    if nm == 'T2': T2D = D
# ② 加權擴大階梯（全股池，奇數）
rows = []
for t in idx:
    js = np.nonzero(odd & um[t] & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(F[60][t]))[0]
    for j in js: rows.append((t, j, SP[t, j], AP[t, j], F[60][t, j] - Bm[60][t], F[60][t, j] - .0077))
U = pd.DataFrame(rows, columns=['t', 'j', 'sp', 'ap', 'x60', 'r60']); U['date'] = d.dates[U.t]; U['期'] = np.where(U.date < '2016-01-01', '2005–15', '2016–24')
core = (U.sp >= 10) & (U.ap < 2.5); ring = ((U.sp >= 10) & (U.ap >= 2.5) & (U.ap < 3.24)) | ((U.sp >= 5) & (U.sp < 10) & (U.ap < 2.5))
ring2 = ((U.sp >= 10) & (U.ap >= 3.24) & (U.ap < 4.26)) | ((U.sp >= 5) & (U.sp < 10) & (U.ap >= 2.5) & (U.ap < 3.24))
res = []
for nm, w in (('核心（價差≥10%、ATR<2.5）', np.where(core, 1., 0.)), ('核心＋外圈 等權', np.where(core | ring, 1., 0.)), ('核心 1＋外圈 0.5', np.where(core, 1., np.where(ring, .5, 0.))),
              ('核心 1＋外圈 0.5＋第二圈 0.25', np.where(core, 1., np.where(ring, .5, np.where(ring2, .25, 0.))))):
    V_ = U.assign(w=w); V_ = V_[V_.w > 0]
    pm = V_.groupby('t').apply(lambda g: pd.Series({'x': np.average(g.x60, weights=g.w), 'ltail': np.average(g.r60 <= -.2, weights=g.w), 'n': len(g), 'neff': g.w.sum() ** 2 / (g.w ** 2).sum()}))
    pm['期'] = np.where(d.dates[pm.index] < pd.Timestamp('2016-01-01'), '2005–15', '2016–24')
    res.append(dict(版本=nm, 每月檔數=pm.n.mean(), 有效檔數=pm.neff.mean(), 每月組合60日超額=pm.x.mean(), 月間標準差=pm.x.std(), 平均除以標準差=pm.x.mean() / pm.x.std(),
                    加權左尾=pm.ltail.mean(), 最差月=pm.x.min(), **{p: pm[pm.期 == p].x.mean() for p in ('2005–15', '2016–24')}))
out.append('\n# ② 加權擴大階梯（奇數全股池、每月等權組合；外圈＝ATR 2.5～3.24 或 價差 5～10%；第二圈再往外一格）\n' + pd.DataFrame(res).to_markdown(index=False, floatfmt='.3f'))
# ③ 高波動×營收的 T2 候選：先跌後漲？限價低接
OA = B.get('OA32'); CA = B.get('CA32'); VALID = B.get('VALID'); LUL = B.get('LUL')
def path(t, j, a):
    t0 = t + 1
    if t0 + 61 >= T or not VALID[t0, j] or not OA[t0, j] > 0 or LUL[t0, j]: return None
    e = OA[t0, j]; c = CA[t0:t0 + 60, j] / e - 1; c20 = c[:20]
    r = dict(最低20=np.nanmin(c20), 最低日=int(np.nanargmin(c20)), 立即60=CA[t0 + 59, j] / e - 1 - .0077)
    for k in (1, 2):
        lim = e * (1 - k * a / 100); hit = np.nonzero(CA[t0:t0 + 20, j] <= lim)[0]     # 收盤觸及即以收盤成交（保守）
        if len(hit):
            th = t0 + hit[0]; r[f'低接{k}ATR'] = CA[t0 + 59, j] / CA[th, j] - 1 - .0077; r[f'成交{k}'] = 1
        else: r[f'低接{k}ATR'] = np.nan; r[f'成交{k}'] = 0
    return r
G = T2D.copy(); G['組'] = np.where((G.ap >= 3.24) & (G.r4.notna()), np.where(G.groupby('t').r4.rank(pct=True) >= .8, '高波動×營收前20%', '高波動×其他'), np.where(G.ap < 3.24, '低中波動', '高波動×無營收'))
rr = []
for _, r in G.iterrows():
    p = path(int(r.t), int(r.j), r.ap)
    if p: rr.append(dict(組=r.組, 期=r.期, **p))
P = pd.DataFrame(rr)
def pagg(g):
    o = {'筆數': len(g), '20日內最低（中位）': g.最低20.median(), '最低出現日（中位）': g.最低日.median(), '20日內曾跌≥10%': (g.最低20 <= -.1).mean(), '立即買持60日': g.立即60.mean()}
    for k in (1, 2):
        f = g[f'成交{k}'] == 1; o[f'{k}ATR低接成交率'] = f.mean(); o[f'{k}ATR成交者60日'] = g.loc[f, f'低接{k}ATR'].mean(); o[f'{k}ATR成交者若立即買'] = g.loc[f, '立即60'].mean(); o[f'{k}ATR未成交者立即買'] = g.loc[~f, '立即60'].mean()
    return pd.Series(o)
out.append('\n# ③ T2 候選：進場後是否先跌（每月取樣、奇數；低接＝20 日內收盤 ≤ 進場開盤 ×(1−k×ATR%) 即以該收盤買，持有到原第 60 日）\n' + P.groupby('組').apply(pagg).T.to_markdown(floatfmt='.3f'))
out.append('\n## 兩期：立即買 vs 1ATR 低接成交者\n' + P.groupby(['組', '期']).apply(lambda g: pd.Series({'筆數': len(g), '立即': g.立即60.mean(), '1ATR成交率': g.成交1.mean(), '1ATR成交者': g.低接1ATR.mean()})).to_markdown(floatfmt='.3f'))
txt = '\n'.join(out); print(txt); os.makedirs('out_tld_pool', exist_ok=True); open('out_tld_pool/結果.md', 'w').write(txt)
