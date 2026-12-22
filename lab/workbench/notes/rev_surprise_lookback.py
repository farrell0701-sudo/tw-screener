# 觀察 O-114（奇數）：年增驚喜回看月數 6～36 的差異；「離 52 週高 >5%、但年增驚喜與毛利率創高都在池內前 1/3」的股票。口徑同 O-113。
import sys, io, contextlib, warnings, json
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
warnings.filterwarnings('ignore')
from data import Base
import wb, M122
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); B = Base(); dates = pd.DatetimeIndex(d.dates); keys = np.asarray(B.keys).astype(str); LB = [6, 9, 12, 18, 24, 36]; COST = .0077
ti = wb._sample_idx('2005-01-01', '2024-08-31', 'M11'); row = {t: i for i, t in enumerate(ti)}; cut = lambda a: np.asarray(a[ti], np.float32)
U, V, R4, DH, WR, F50 = np.asarray(B.get('U'), bool), np.asarray(B.get('VALID'), bool), np.asarray(B.get('R4M'), float), np.asarray(B.get('DHC250'), float), np.asarray(B.get('WR50'), float), wb._fwd(50)
W = wb._rev_monthly(); r1 = W / W.shift(12) - 1; S = {}
for n in LB: m = r1.shift(1).rolling(n, min_periods=int(np.ceil(n * 10 / 12))); sd = m.std(); S[n] = cut(wb._rev_daily((r1 - m.mean()) / sd.where(sd > 0)))
chk = cut(wb.f('rev_surprise').a); assert np.nanmax(np.abs(S[12] - chk)) < 1e-3 * (1 + np.nanmax(np.abs(chk)))
Q = M122.fin_factors(dates)['Q5 毛利率創高']; Q.columns = Q.columns.astype(str); Q = cut(Q.reindex(columns=keys).reindex(index=dates.to_period('M') - 1).to_numpy(np.float32)); mkt = wb._fwd_mkt(50)
R = []
for t in ti:
    j = np.nonzero(U[t] & np.isfinite(R4[t]))[0]
    if len(j) <= 50: continue
    j = j[(R4[t, j] >= np.quantile(R4[t, j], .9)) & V[t, j] & (d.parity[j] == 1) & np.isfinite(F50[t, j])]
    if len(j) >= 15: R.append(pd.DataFrame({'t': t, 'r': F50[t, j] - COST, 'dh': DH[t, j], 'wr': WR[t, j], 'gm': Q[row[t], j], 'mk': mkt[t]} | {f's{n}': S[n][row[t], j] for n in LB}))
D = pd.concat(R, ignore_index=True); D['yr'] = dates[D.t].year; print('各回看月數涵蓋率', {n: round(float(D[f's{n}'].notna().mean()), 3) for n in LB})
D['x'] = D.r - D.groupby('t').r.transform('mean'); D['far'] = D.dh < -.05; D['x1'] = ~D.far & (D.wr < 20); D['gp'] = D.groupby('t').gm.rank(pct=True)
C = D[D[[f's{n}' for n in LB]].notna().all(axis=1)].copy(); C = C[C.groupby('t').r.transform('size') >= 15].copy(); C['x'] = C.r - C.groupby('t').r.transform('mean'); print(f'共同樣本 {len(C):,} 筆／{C.t.nunique()} 月／起 {dates[C.t.min()].date()}')
ys = np.arange(2005, 2025); rng = np.random.default_rng(4); WT = np.array([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(2000)])
def diff(T, val, a, b=None):
    y = T.yr.to_numpy() - 2005; v = T[val].to_numpy(float); f = lambda m: (np.bincount(y[m], v[m], 20), np.bincount(y[m], minlength=20)); sa, na = f(a); e = sa.sum() / na.sum(); z = WT @ sa / np.maximum(WT @ na, 1)
    if b is not None: sb, nb = f(b); e -= sb.sum() / nb.sum(); z = z - WT @ sb / np.maximum(WT @ nb, 1)
    return [round(float(q) * 100, 2) for q in (e, *np.percentile(z, [2.5, 97.5]))]
def era(T, val, a, b=None):
    o = []
    for k in (T.yr <= 2015, T.yr > 2015): k = k.to_numpy(); o.append(round(float(T[val][a & k].mean() - (T[val][b & k].mean() if b is not None else 0)) * 100, 2))
    return o
q5 = lambda T, c: np.ceil(T.groupby('t')[c].rank(pct=True) * 5 - 1e-9).clip(1, 5).to_numpy(); out = {'A': [], 'B': [], 'Q': {}}
print('\nA. 高 1/5 − 低 1/5（50 日同日去均值，點）；共同樣本')
for lab, k in (('整個營收池', np.ones(len(C), bool)), ('離高 >5%', C.far.to_numpy()), ('離高 ≤5%', ~C.far.to_numpy())):
    T = C[k].copy(); T = T[T.groupby('t').r.transform('size') >= 8].copy(); T['x'] = T.r - T.groupby('t').r.transform('mean')
    for n in LB:
        q = q5(T, f's{n}'); h, l = q == 5, q == 1; a = dict(池=lab, 月=n, d=diff(T, 'x', h, l), 期=era(T, 'x', h, l), 左尾高低=[round(float((T.r[m] <= -.2).mean()) * 100, 1) for m in (h, l)], 右尾高低=[round(float((T.r[m] >= .3).mean()) * 100, 1) for m in (h, l)], n=len(T)); out['A'].append(a); print(a)
print('兩兩排序相關（同日百分位）'); RK = C.groupby('t')[[f's{n}' for n in LB]].rank(pct=True); print(RK.corr().round(2).to_string())
print('\nB. 離高 >5% 且 驚喜、毛利率都在池內前 1/3（全池算百分位；不要求共同樣本以外的條件）')
def desc(T, m, nm, n):
    g = T[m].groupby('t'); return dict(組=nm, 月=n, 筆=int(m.sum()), 每月檔=round(m.sum() / T.t.nunique(), 1), 淨=round(float(T.r[m].mean()) * 100, 2), 中位=round(float(T.r[m].median()) * 100, 2), 期淨=era(T, 'r', m), 比池=diff(T, 'x', m), 期比池=era(T, 'x', m), 左尾=round(float((T.r[m] <= -.2).mean()) * 100, 1), 右尾=round(float((T.r[m] >= .3).mean()) * 100, 1))
far, x1 = C.far.to_numpy(), C.x1.to_numpy(); gh = (C.gp > 2 / 3).to_numpy(); al = np.ones(len(C), bool)
for nm, m in (('全池', al), ('X1 主候選（奇）', x1), ('離高 >5% 全部', far), ('離高 >5%＋毛利率高', far & gh)): r = desc(C, m, nm, 0); out['B'].append(r); print(r)
P = {}
for n in LB:
    sh = (C.groupby('t')[f's{n}'].rank(pct=True) > 2 / 3).to_numpy(); m = far & sh & gh; P[n] = m; r = desc(C, m, '離高 >5%＋兩者都高', n); r['比其他遠股'] = diff(C, 'x', m, far & ~m); r['期比遠股'] = era(C, 'x', m, far & ~m); r['比X1'] = diff(C, 'x', m, x1); out['B'].append(r); print(r)
m = far & (C.groupby('t')['s12'].rank(pct=True) > 2 / 3).to_numpy(); r = desc(C, m, '離高 >5%＋驚喜高', 12); out['B'].append(r); print(r)
for lo, hi, nm in ((-.15, -.05, '離高 5～15%'), (-9, -.15, '離高 >15%')): k = ((C.dh >= lo) & (C.dh < hi)).to_numpy(); print(desc(C, k & P[12], nm + '＋兩者都高', 12)); print(desc(C, k, nm + ' 全部', 0))
# 和 X1 的關係（每月一批的 50 日報酬；減大盤報酬指數）
G = lambda m: C[m].groupby('t').r.mean(); mk = C.groupby('t').mk.first(); a, b = G(P[12]), G(x1); J = pd.concat([a, b, mk], axis=1, keys=['F', 'X', 'M']).dropna(); w = J[J.X <= J.X.quantile(.2)]
print(f'\nC. 與 X1（奇）：共同月數 {len(J)}；淨報酬相關 {J.F.corr(J.X):.2f}、扣大盤後 {(J.F - J.M).corr(J.X - J.M):.2f}；X1 最差 1/5 月份：X1 {w.X.mean():+.1%}、本組 {w.F.mean():+.1%}、大盤 {w.M.mean():+.1%}；本組空月 {C.t.nunique() - a.size}；門檻改前 1/2：', end='')
m = far & (C.gp > .5).to_numpy() & (C.groupby('t')['s12'].rank(pct=True) > .5).to_numpy(); print(desc(C, m, '1/2', 12))
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False)) if len(sys.argv) > 1 else None
# D. 不同回看月數的「高 − 低」差距，相對 12 個月的成對差（同一批年份重抽）
print('\nD. 相對 12 個月的成對差（點，95%）')
for lab, k in (('整個營收池', al), ('離高 >5%', far), ('離高 ≤5%', ~far), ('X1 主候選（奇）', x1)):
    T = C[k].copy(); T = T[T.groupby('t').r.transform('size') >= 5].copy(); T['x'] = T.r - T.groupby('t').r.transform('mean'); y = T.yr.to_numpy() - 2005; v = T.x.to_numpy(float); Z = {}
    for n in LB:
        q = q5(T, f's{n}'); f = lambda m: (np.bincount(y[m], v[m], 20), np.bincount(y[m], minlength=20)); (a, na), (b, nb) = f(q == 5), f(q == 1); Z[n] = (a.sum() / na.sum() - b.sum() / nb.sum(), WT @ a / np.maximum(WT @ na, 1) - WT @ b / np.maximum(WT @ nb, 1))
    print(lab, f'n={len(T)}', {n: f'{Z[n][0] * 100:+.1f}；差 {(Z[n][0] - Z[12][0]) * 100:+.1f} [{np.percentile(Z[n][1] - Z[12][1], 2.5) * 100:+.1f}, {np.percentile(Z[n][1] - Z[12][1], 97.5) * 100:+.1f}]' for n in LB})
print('\nE. X1 主候選（奇）名單內，驚喜分組（同日去均值，點）')
T = C[x1].copy(); T = T[T.groupby('t').r.transform('size') >= 5].copy(); T['x'] = T.r - T.groupby('t').r.transform('mean'); print('筆數', len(T), '月數', T.t.nunique())
for n in LB:
    p = T.groupby('t')[f's{n}'].rank(pct=True).to_numpy(); s = {}
    for nm, h, l in (('1/5', p > .8, p <= .2), ('1/3', p > 2 / 3, p <= 1 / 3), ('1/2', p > .5, p <= .5)): s[nm] = (diff(T, 'x', h, l), era(T, 'x', h, l))
    h, l = p > .5, p <= .5; print(n, s, '半數左尾', [round(float((T.r[m] <= -.2).mean()) * 100, 1) for m in (h, l)], '右尾', [round(float((T.r[m] >= .3).mean()) * 100, 1) for m in (h, l)], '淨', [round(float(T.r[m].mean()) * 100, 1) for m in (h, l)])
p = T.groupby('t').s12.rank(pct=True).to_numpy(); print('12 月、1/2，逐年高−低', {int(k): round(float(g.x[p[T.index.get_indexer(g.index)] > .5].mean() - g.x[p[T.index.get_indexer(g.index)] <= .5].mean()) * 100, 1) for k, g in T.groupby('yr')})
h = p > .5; u = T.x.to_numpy(); print('去掉報酬最高 1% 後 高−低', round((T.x[h & (T.r < T.r.quantile(.99))].mean() - T.x[~h & (T.r < T.r.quantile(.99))].mean()) * 100, 2), '中位差', round((T.r[h].median() - T.r[~h].median()) * 100, 2))
