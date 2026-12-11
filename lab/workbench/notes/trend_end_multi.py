# 承 trend_end.py：多因子共振（奇數代碼）。門檻與模型只用 2005–2014 決策點；2015–2024-05 為驗證段
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
from sklearn.linear_model import LogisticRegression
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
E = pd.read_pickle('/home/claude/tw-screener/lab/cache/trend_end.pkl')
E['波動'] = np.asarray(wb.f('atrp', n=20).a, np.float64)[E.pk, E.j]
E['r60raw'] = E.r60; E['左尾'] = (E.r60 <= -0.2).astype(float)
# 危險方向：+1＝越大越危險，−1＝越小越危險
F = {'波動': 1, '高點乖離50': 1, 'MA50斜率': 1, '前段漲幅': 1, '跌10天數': -1, '最大單日跌': -1, '下跌量比': 1, '威廉50': 1}
E = E.dropna(subset=list(F) + ['x60']).reset_index(drop=True)
TR = E.date <= '2014-12-31'; TE = ~TR
L_ = [f'# 趨勢結束：多因子共振（訓練 2005–14：{TR.sum()} 筆；驗證 2015–2024-05：{TE.sum()} 筆）\n', '## 跡象間 Spearman 相關（全部）\n' + E[list(F)].corr('spearman').round(2).to_markdown()]
# 1) 數燈
for f, s in F.items():
    th = E.loc[TR, f].quantile(0.8 if s > 0 else 0.2); E[f'燈_{f}'] = (E[f] >= th) if s > 0 else (E[f] <= th)
E['燈數'] = E[[f'燈_{f}' for f in F]].sum(axis=1)
def agg(g):
    return pd.Series({'筆數': len(g), '結束率': g.結束.mean(), '延續率': g.延續.mean(), '20日超額': g.x20.mean(), '60日超額': g.x60.mean(), '60日跌>20%': g.左尾.mean()})
E['燈組'] = pd.cut(E.燈數, [-1, 0, 1, 2, 3, 4, 8], labels=['0', '1', '2', '3', '4', '5+'])
for nm, m in (('訓練 2005–14', TR), ('驗證 2015–24', TE)):
    L_.append(f'\n## 亮燈數（{nm}）\n' + E[m].groupby('燈組', observed=True).apply(agg).to_markdown(floatfmt='.3f'))
# 2) 去重複：「急漲」群（波動、乖離、斜率、漲幅）算 1 盞＋「急跌」群（跌10天數、最大單日跌）算 1 盞＋下跌量比＋威廉
E['急漲燈'] = E[['燈_波動', '燈_高點乖離50', '燈_MA50斜率', '燈_前段漲幅']].sum(axis=1) >= 2
E['急跌燈'] = E[['燈_跌10天數', '燈_最大單日跌']].any(axis=1)
E['獨立燈數'] = E.急漲燈.astype(int) + E.急跌燈.astype(int) + E['燈_下跌量比'].astype(int) + E['燈_威廉50'].astype(int)
for nm, m in (('訓練 2005–14', TR), ('驗證 2015–24', TE)):
    L_.append(f'\n## 獨立燈數（急漲群、急跌群、下跌量大、威廉高各 1 盞；{nm}）\n' + E[m].groupby('獨立燈數').apply(agg).to_markdown(floatfmt='.3f'))
L_.append('\n## 兩群交叉（驗證段）\n' + E[TE].groupby(['急漲燈', '急跌燈']).apply(agg).to_markdown(floatfmt='.3f'))
# 3) 邏輯迴歸（排名分數 → 結束），訓練段估計、驗證段分十等分
R = E[list(F)].rank(pct=True)
for f, s in F.items(): R[f] = R[f] if s > 0 else 1 - R[f]
lr = LogisticRegression(C=1.0).fit(R[TR], E.loc[TR, '結束']); E['模型機率'] = lr.predict_proba(R)[:, 1]
L_.append('\n## 邏輯迴歸係數（排名分數，正＝越危險越易結束）\n' + pd.Series(lr.coef_[0], index=list(F)).round(2).to_frame('係數').to_markdown())
from sklearn.metrics import roc_auc_score
L_.append(f'\nAUC（結束 vs 非結束）：訓練 {roc_auc_score(E.loc[TR, "結束"], E.loc[TR, "模型機率"]):.3f}、驗證 {roc_auc_score(E.loc[TE, "結束"], E.loc[TE, "模型機率"]):.3f}；只用波動一個：驗證 {roc_auc_score(E.loc[TE, "結束"], E.loc[TE, "波動"]):.3f}')
E['模型十分位'] = pd.qcut(E.模型機率.rank(method='first'), 10, labels=[f'D{i}' for i in range(1, 11)])
L_.append('\n## 模型機率十分位（驗證段）\n' + E[TE].groupby('模型十分位', observed=True).apply(agg).to_markdown(floatfmt='.3f'))
# 4) 波動中性：在波動三分位內，模型（不含波動）的增量
lr2 = LogisticRegression().fit(R.loc[TR, [f for f in F if f != '波動']], E.loc[TR, '結束']); E['模型不含波動'] = lr2.predict_proba(R[[f for f in F if f != '波動']])[:, 1]
E['波動T'] = pd.qcut(E.波動, 3, labels=['低波動', '中波動', '高波動'])
rows = []
for v, g in E[TE].groupby('波動T', observed=True):
    q = pd.qcut(g.模型不含波動.rank(method='first'), 5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])
    t = g.groupby(q, observed=True).apply(agg); t.index = [f'{v}-{i}' for i in t.index]; rows.append(t)
L_.append('\n## 波動三分位內，不含波動的模型五分位（驗證段）\n' + pd.concat(rows).to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt); open('out_trend_end/結果_多因子.md', 'w').write(txt); E.to_pickle('/home/claude/tw-screener/lab/cache/trend_end_multi.pkl')
# 圖
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
panels = [('亮燈數（8 個跡象）', E[TE].groupby('燈組', observed=True).apply(agg)), ('獨立燈數（同類合併）', E[TE].groupby('獨立燈數').apply(agg)),
          ('模型機率十分位', E[TE].groupby('模型十分位', observed=True).apply(agg))]
for a, (ttl, tb) in zip(ax, panels):
    x = np.arange(len(tb)); a.bar(x, tb.結束率 * 100, .6, color=BLUE)
    for xi, v, n in zip(x, tb.結束率 * 100, tb.筆數): a.text(xi, v + 1, f'{v:.0f}\nn{int(n)}', ha='center', fontsize=6.8, color=INK)
    b = a.twinx(); b.plot(x, tb['60日超額'] * 100, '-o', color=ORANGE, lw=1.8, ms=4); b.axhline(0, color=ORANGE, lw=.6, alpha=.5); b.set_ylim(-8, 8); b.tick_params(colors=ORANGE, labelsize=7)
    b.spines[['top']].set_visible(False); a.set_xticks(x, [str(i) for i in tb.index], fontsize=7.5); a.set_ylim(0, 90); a.set_title(ttl)
fig.suptitle('趨勢股跌 10% 那天的多因子共振（驗證段 2015–2024-05；門檻與模型只用 2005–14）：結束率（藍條，%）與 60 日超額（橘線，右軸 %）', fontsize=10.5, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, '奇數代碼。8 個跡象：高點波動、高點乖離 50 日線、50 日線斜率、前段漲幅、跌 10% 天數（短）、最大單日跌（深）、下跌期量比、威廉 50（高）；各落在訓練段最危險 20% 亮 1 盞。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.92)); fig.savefig('out_trend_end/圖4_多因子共振.png', dpi=140)
