# 承 trend_end.py：控制波動度（高點時 ATR%20）後，過熱程度與結束率、60 日超額
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
E = pd.read_pickle('/home/claude/tw-screener/lab/cache/trend_end.pkl')
A = np.asarray(wb.f('atrp', n=20).a, np.float64); E['波動'] = A[E.pk, E.j]; E['波動T'] = pd.qcut(E.波動, 3, labels=['低波動', '中波動', '高波動'])
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(2, 3, figsize=(13, 6.6)); out = []
for r_, f in enumerate(['距MA50', '下跌量比']):
    for k, (v, g) in enumerate(E.groupby('波動T', observed=True)):
        q = pd.qcut(g[f].rank(method='first'), 5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])
        tb = g.groupby(q, observed=True).agg(切點=(f, 'median'), 筆數=('結束', 'size'), 結束率=('結束', 'mean'), x60=('x60', 'mean')); out.append(f'\n{f}｜{v}\n' + tb.to_markdown(floatfmt='.3f'))
        a = ax[r_, k]; x = np.arange(5); a.bar(x, tb.結束率 * 100, .6, color=BLUE)
        for xi, val in zip(x, tb.結束率 * 100): a.text(xi, val + 1, f'{val:.0f}', ha='center', fontsize=7.5, color=INK)
        b = a.twinx(); b.plot(x, tb.x60 * 100, '-o', color=ORANGE, lw=1.8, ms=4); b.axhline(0, color=ORANGE, lw=.6, alpha=.4); b.set_ylim(-6, 6); b.tick_params(colors=ORANGE, labelsize=7); b.spines[['top']].set_visible(False)
        a.set_xticks(x, [f'{c:+.0%}' if f == '距MA50' else f'{c:.2f}' for c in tb.切點], fontsize=7.5); a.set_ylim(0, 75)
        a.set_title(f'{v}：{"決策點距 50 日線" if f == "距MA50" else "下跌期均量 ÷ 高點前 20 日均量"}')
fig.suptitle('控制波動度後：結束率（藍條，%）與之後 60 日超額（橘線，右軸 %）', fontsize=11, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, '奇數代碼、決策點 2005-01～2024-05；波動＝高點當日 ATR(20)÷收盤，三分位。x 軸＝各五分位中位數。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.94)); fig.savefig('out_trend_end/圖3_控制波動.png', dpi=140)
open('out_trend_end/結果_控制波動.md', 'w').write('\n'.join(out))
