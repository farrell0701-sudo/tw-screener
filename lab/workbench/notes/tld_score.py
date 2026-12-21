# 觀察 O-103（奇數）：T_ld 強勢池的報酬分布 × 5 因子計分（R4 營收創高、離 52 週高 ≤5%、階梯、散戶減少、毛利率創高；另 ΔT_ld10>0 為第 6 項）；各因子分辨力排序（同日去均值）
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
from data import Base
import wb, M122
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); B = Base(); assert list(B.keys) == list(d.keys); dates = pd.DatetimeIndex(d.dates); C = d.C
POOL = np.asarray(B.get('pool'), bool); U = np.asarray(B.get('U'), bool)
R4 = np.asarray(B.get('R4M'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64); B4 = np.asarray(B.get('B4'), np.float64); TLD = np.asarray(B.get('TLD'), np.float64)
Q5m = M122.fin_factors(dates)['Q5 毛利率創高']; Q5m.columns = Q5m.columns.astype(str)
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
SI = np.digitize(np.nan_to_num(SP, nan=-99), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP, nan=99), [1.80, 2.50, 3.24, 4.26])
STAIR = np.zeros(C.shape, bool)
for a, b in [(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)]: STAIR |= (SI == a) & (AI == b)
F = {h: wb._fwd(h) for h in (20, 50)}; um = wb._mask(wb.universe(min_amt_q=0.2)); Bm = {h: np.nanmean(np.where(um, F[h], np.nan), 1) for h in F}
keys = np.asarray(B.keys).astype(str); odd = d.parity == 1
ds = pd.Series(dates, index=dates); s = ds[(ds.dt.day > 10) & (ds >= '2005-01-01') & (ds <= '2024-08-31')]; samp = s.groupby(s.dt.to_period('M')).min()
rows = []
for per, t0 in samp.items():
    t = dates.get_loc(t0)
    js = np.nonzero(POOL[t] & odd & np.isfinite(F[50][t]) & np.isfinite(F[20][t]))[0]
    if len(js) == 0: continue
    r4c = np.nanquantile(R4[t][U[t]], 0.9) if np.isfinite(R4[t][U[t]]).any() else np.nan
    q5 = Q5m.loc[per - 1].reindex(keys[js]).to_numpy() if (per - 1) in Q5m.index else np.full(len(js), np.nan)
    for i, j in enumerate(js):
        rows.append(dict(t=t, j=j, R4=R4[t, j] >= r4c, DH=DH[t, j] >= -0.05, ST=STAIR[t, j], RT=B4[t, j] < 0, GM=q5[i] > 0,
                         TL=(TLD[t, j] - TLD[t - 10, j]) > 0, q5ok=np.isfinite(q5[i]), b4ok=np.isfinite(B4[t, j]),
                         x20=F[20][t, j] - Bm[20][t], x50=F[50][t, j] - Bm[50][t], r20=F[20][t, j] - .0077, r50=F[50][t, j] - .0077))
D = pd.DataFrame(rows); D['yr'] = dates[D.t].year; D['期'] = np.where(D.yr <= 2015, '2005–15', '2016–24')
FAC = {'R4': 'R4 營收創高（股池前 10%）', 'DH': '離 52 週高 ≤ 5%', 'ST': '階梯（價差％×ATR％）', 'RT': '散戶 1 月減少', 'GM': '毛利率創高', 'TL': 'T_ld 10 日上升'}
D['分數5'] = D[['R4', 'DH', 'ST', 'RT', 'GM']].sum(1); D['分數6'] = D['分數5'] + D.TL
for h in (20, 50): D[f'xd{h}'] = D[f'x{h}'] - D.groupby('t')[f'x{h}'].transform('mean')
D['ltl'] = (D.r50 <= -.2).astype(float); D['rtl'] = (D.r50 >= .3).astype(float)
D.to_pickle(LAB / 'cache/tld_score.pkl')
out = [f'# O-103 T_ld 強勢池 × 因子計分（奇數；每月 10 日後第一個交易日 2005-01～2024-08；{len(D):,} 筆、每月平均 {D.groupby("t").size().mean():.0f} 檔；隔日開盤、20／50 日；超額＝減股池等權）\n',
       '因子是否成立：' + '；'.join(f'{v} {D[k].mean():.0%}' for k, v in FAC.items()) + f'（毛利率資料涵蓋 {D.q5ok.mean():.0%}、散戶 {D.b4ok.mean():.0%}，缺資料記為不成立）\n']
def qs(x): return pd.Series({'筆數': len(x), '占比': len(x) / len(D), '20日超額': x.x20.mean(), '50日超額': x.x50.mean(), '50日同日去均值': x.xd50.mean(), '50日淨中位': x.r50.median(),
                              '50日 P10': x.r50.quantile(.1), '50日 P90': x.r50.quantile(.9), '左尾≤−20%': x.ltl.mean(), '右尾≥+30%': x.rtl.mean(), '2005–15 50日': x[x.期 == '2005–15'].x50.mean(), '2016–24 50日': x[x.期 == '2016–24'].x50.mean()})
for sc in ('分數5', '分數6'):
    out.append(f'\n## {sc}（{"5 因子" if sc == "分數5" else "5 因子＋T_ld 10 日上升"}）\n' + D.groupby(sc).apply(qs).to_markdown(floatfmt='.3f'))
# 分辨力排序：單因子（成立−不成立，同日去均值）＋多因子同時（同日去均值後迴歸）
rng = np.random.default_rng(4); ys = D.yr.unique(); by = {y: D[D.yr == y] for y in ys}
rr = []
for k, v in FAC.items():
    dif = D[D[k]].xd50.mean() - D[~D[k]].xd50.mean()
    bs = []
    for _ in range(300):
        z = pd.concat([by[y] for y in rng.choice(ys, len(ys))]); bs.append(z[z[k]].xd50.mean() - z[~z[k]].xd50.mean())
    p = {per: D[(D.期 == per) & D[k]].xd50.mean() - D[(D.期 == per) & ~D[k]].xd50.mean() for per in ('2005–15', '2016–24')}
    rr.append({'因子': v, '成立比例': D[k].mean(), '50日差（同日去均值）': dif, '區間': f'{np.quantile(bs, .025):+.2%}～{np.quantile(bs, .975):+.2%}', '2005–15': p['2005–15'], '2016–24': p['2016–24'],
               '20日差': D[D[k]].xd20.mean() - D[~D[k]].xd20.mean(), '左尾差': D[D[k]].ltl.mean() - D[~D[k]].ltl.mean(), '右尾差': D[D[k]].rtl.mean() - D[~D[k]].rtl.mean()})
X = D[list(FAC)].astype(float); X = X - X.groupby(D.t).transform('mean'); y = D.xd50
beta = np.linalg.lstsq(np.c_[X.to_numpy()], y.to_numpy(), rcond=None)[0]
bb = []
for _ in range(300):
    idx = np.concatenate([np.nonzero(D.yr.to_numpy() == yy)[0] for yy in rng.choice(ys, len(ys))])
    bb.append(np.linalg.lstsq(X.to_numpy()[idx], y.to_numpy()[idx], rcond=None)[0])
bb = np.array(bb)
for i, r in enumerate(rr): r['同時控制其他 5 項'] = beta[i]; r['控制後區間'] = f'{np.quantile(bb[:, i], .025):+.2%}～{np.quantile(bb[:, i], .975):+.2%}'
R = pd.DataFrame(rr).sort_values('同時控制其他 5 項', ascending=False)
out.append('\n## 分辨力排序（50 日超額；同日去均值；依「同時控制其他 5 項」排序）\n' + R.to_markdown(index=False, floatfmt='+.3f'))
cm = D[list(FAC)].astype(float).corr().round(2); cm.index = cm.columns = [FAC[k][:6] for k in FAC]
out.append('\n因子間相關：\n' + cm.to_markdown())
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_TLD計分.md', 'w').write(txt)
