# 觀察（奇數）：QT 穩勢區的優勢是否只是市值／流動性／產業效應
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; um = wb._mask(wb.universe(min_amt_q=0.2))
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
QT = np.isfinite(SP) & np.isfinite(AP) & (((SP >= 10) & (AP < 2.5)) | ((SP >= 30) & (SP < 50) & (AP >= 2.5) & (AP < 4.26)))
SH = wb._shares()[0]; RAW = d.P['C'] if hasattr(d.P, '__getitem__') and 'C' in getattr(d.P, 'keys', lambda: [])() else C
MC = SH * C; AMT20 = pd.DataFrame(d.AMT).rolling(20, min_periods=15).mean().to_numpy()
F = {h: wb._fwd(h) for h in (50, 60)}; Bm = {h: np.nanmean(np.where(um, F[h], np.nan), 1) for h in F}
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); rows = []
for t in idx:
    js = np.nonzero((d.parity == 1) & um[t] & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(F[50][t]))[0]
    mq = pd.Series(MC[t, js]).rank(pct=True).to_numpy(); aq = pd.Series(AMT20[t, js]).rank(pct=True).to_numpy()
    for n, j in enumerate(js): rows.append((t, j, QT[t, j], SP[t, j], AP[t, j], mq[n], aq[n], d.industry[j], F[50][t, j] - Bm[50][t], F[50][t, j] - .0077, F[60][t, j] - Bm[60][t]))
D = pd.DataFrame(rows, columns=['t', 'j', 'QT', 'sp', 'ap', 'mcq', 'amtq', 'ind', 'x50', 'r50', 'x60']); D['date'] = d.dates[D.t]; D['期'] = np.where(D.date < '2016-01-01', '2005–15', '2016–24')
D['lefttail'] = (D.r50 <= -.2).astype(float)
lab5 = ['Q1 最小', 'Q2', 'Q3', 'Q4', 'Q5 最大']
D['市值'] = pd.cut(D.mcq, [0, .2, .4, .6, .8, 1.0001], labels=lab5); D['成交額'] = pd.cut(D.amtq, [0, .2, .4, .6, .8, 1.0001], labels=lab5)
out = [f'# QT 優勢 × 市值／成交額／產業（奇數、每月取樣 2005-01～2024-08；{len(D)} 筆、市值缺值 {D.mcq.isna().mean():.1%}）\n']
out.append(f'ATR% 與市值百分位 Spearman {D[["ap", "mcq"]].corr(method="spearman").iloc[0, 1]:.2f}；與成交額 {D[["ap", "amtq"]].corr(method="spearman").iloc[0, 1]:.2f}；QT 與非 QT 的市值百分位中位 {D[D.QT].mcq.median():.2f} vs {D[~D.QT].mcq.median():.2f}\n')
rng = np.random.default_rng(1)
def by_bucket(key):
    rows = []
    for b, g in D.groupby(key, observed=True):
        a, o = g[g.QT], g[~g.QT]; yr = g.date.dt.year; ys = np.unique(yr); bym = {y: g[yr == y] for y in ys}
        def dif(x): return x[x.QT].x50.mean() - x[~x.QT].x50.mean()
        bs = [dif(pd.concat([bym[y] for y in rng.choice(ys, len(ys))])) for _ in range(300)]
        rows.append(dict(組=b, 占QT比例=a.shape[0] / D.QT.sum(), 組內QT比例=g.QT.mean(), QT筆數=len(a), QT_50日=a.x50.mean(), 其他_50日=o.x50.mean(), 差=dif(g), 下界=np.quantile(bs, .025), 上界=np.quantile(bs, .975),
                         QT左尾=a.lefttail.mean(), 其他左尾=o.lefttail.mean(), 差_2005_15=dif(g[g.期 == '2005–15']), 差_2016_24=dif(g[g.期 == '2016–24'])))
    return pd.DataFrame(rows)
for key in ('市值', '成交額'):
    out.append(f'\n## 同一{key}五分位內：QT vs 其他（50 日超額）\n' + by_bucket(key).to_markdown(index=False, floatfmt='.3f'))
# 分解
for key in ('市值', '成交額'):
    g_all = D.groupby(key, observed=True).x50.mean(); Q = D[D.QT].dropna(subset=[key]); exp = Q[key].map(g_all).astype(float).mean()
    gl = D.groupby(key, observed=True).lefttail.mean(); expl = Q[key].map(gl).astype(float).mean()
    out.append(f'\n**分解（{key}）**：QT 平均 {Q.x50.mean():+.2%} ＝ 全體 {D.x50.mean():+.2%} ＋ {key}落點 {exp - D.x50.mean():+.2%} ＋ 同{key}內增量 {Q.x50.mean() - exp:+.2%}；QT 左尾 {Q.lefttail.mean():.1%} vs 同{key}期望 {expl:.1%}')
# 價差 × 市值：QT 只是「強勢大型股」？在價差 ≥10% 的股票內，比較低 ATR vs 高 ATR（同市值）
S = D[D.sp >= 10].copy(); S['低波動'] = S.ap < 2.5
t2 = S.groupby(['市值', '低波動'], observed=True).agg(筆數=('x50', 'size'), x50=('x50', 'mean'), 左尾=('lefttail', 'mean')).unstack()
out.append('\n## 價差 ≥10% 的股票內：ATR <2.5 vs ≥2.5，依市值五分位\n' + t2.to_markdown(floatfmt='.3f'))
# 產業（現況分類）
I = D.groupby('ind').agg(全部=('x50', 'size'), QT=('QT', 'sum')); I['QT占比'] = I.QT / D.QT.sum(); I['產業內QT率'] = I.QT / I.全部
top = I.sort_values('QT', ascending=False).head(12).index
rr = []
for ind in top:
    g = D[D.ind == ind]; rr.append(dict(產業=ind, QT筆數=int(g.QT.sum()), 占QT=g.QT.sum() / D.QT.sum(), 產業內QT率=g.QT.mean(), QT_50日=g[g.QT].x50.mean(), 其他_50日=g[~g.QT].x50.mean(), 差=g[g.QT].x50.mean() - g[~g.QT].x50.mean(),
                                       QT左尾=g[g.QT].lefttail.mean(), 其他左尾=g[~g.QT].lefttail.mean()))
out.append('\n## 產業（現況分類，非時點；QT 筆數前 12 大）\n' + pd.DataFrame(rr).to_markdown(index=False, floatfmt='.3f'))
gi = D.groupby('ind').x50.mean(); Q = D[D.QT]; expi = Q.ind.map(gi).mean()
pos = sum(1 for r in rr if r['差'] > 0)
out.append(f'\n**分解（產業）**：QT {Q.x50.mean():+.2%} ＝ 全體 {D.x50.mean():+.2%} ＋ 產業落點 {expi - D.x50.mean():+.2%} ＋ 同產業內增量 {Q.x50.mean() - expi:+.2%}；前 12 大產業中 QT 勝出 {pos}／12；QT 前 3 大產業占 {I.sort_values("QT", ascending=False).QT占比.head(3).sum():.0%}')
# 同時控制：市值五分位 × 產業 cell 內 QT − 其他（以 QT 筆數加權）
D['cell'] = D.市值.astype(str) + '|' + D.ind
cm = D.groupby(['cell', 'QT']).x50.mean().unstack(); cn = D[D.QT].groupby('cell').size(); ok = cm.dropna().index.intersection(cn.index)
w = cn[ok]; diff = (cm.loc[ok, True] - cm.loc[ok, False]); out.append(f'\n**同時控制市值五分位 × 產業**：QT − 其他（以 QT 筆數加權）{np.average(diff, weights=w):+.2%}（涵蓋 {w.sum() / D.QT.sum():.0%} 的 QT 筆數）；原始差 {D[D.QT].x50.mean() - D[~D.QT].x50.mean():+.2%}')
txt = '\n'.join(out); print(txt); os.makedirs('out_qt', exist_ok=True); open('out_qt/結果_市值產業.md', 'w').write(txt)
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for k, key in enumerate(('市值', '成交額')):
    B_ = by_bucket(key); x = np.arange(5); a = ax[k]
    a.bar(x - .2, B_.QT_50日 * 100, .38, color='#257de0', label='QT'); a.bar(x + .2, B_.其他_50日 * 100, .38, color='#bbbbbb', label='其他')
    for xx, q, l in zip(x, B_.QT_50日 * 100, B_.組內QT比例): a.text(xx - .2, q + .05, f'{l:.0%}', ha='center', fontsize=7.5, color='#1f4e8c')
    a.axhline(0, color='#666', lw=.7); a.set_xticks(x); a.set_xticklabels(lab5); a.set_title(f'同一{key}五分位內：50 日超額（藍字＝該組 QT 占比）'); a.legend(frameon=False, fontsize=8)
fig.suptitle('QT 優勢是不是大型股或高流動性效應？｜奇數代碼、每月取樣 2005-01～2024-08', x=.01, ha='left', fontsize=11.5)
fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig('out_qt/fig_qt_size.png', dpi=140)
