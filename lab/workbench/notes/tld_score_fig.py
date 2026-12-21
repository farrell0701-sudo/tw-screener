import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab'); OUT = LAB / 'workbench/notes/out_send'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 10})
D = pd.read_pickle(LAB / 'cache/tld_score.pkl')
INK, MUT, BLUE, LB = '#1f2328', '#6e7781', '#2f6fb3', '#a9c6e8'
fig, axs = plt.subplots(1, 2, figsize=(11, 5.2), sharey=False)
for ax, h in zip(axs, (20, 50)):
    col = f'r{h}'; labs = []
    for s in range(6):
        x = D[D.分數5 == s][col]
        if len(x) == 0: continue
        p10, p25, p50, p75, p90 = x.quantile([.1, .25, .5, .75, .9])
        ax.plot([s, s], [p10, p90], color=MUT, lw=1.2, zorder=1)
        ax.add_patch(plt.Rectangle((s - .28, p25), .56, p75 - p25, facecolor=LB, edgecolor=BLUE, lw=1, zorder=2))
        ax.plot([s - .28, s + .28], [p50, p50], color=BLUE, lw=2, zorder=3)
        ax.scatter([s], [x.mean()], color=INK, s=22, zorder=4)
        lt = (x <= -.2).mean() if h == 50 else (x <= -.15).mean()
        labs.append(f'{s} 分\nn={len(x):,}\n左尾 {lt:.0%}')
    ax.axhline(0, color=MUT, lw=.8, ls=':')
    ax.set_xticks(range(6)); ax.set_xticklabels(labs, fontsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title(f'{h} 日淨報酬（扣成本）', loc='left', fontsize=11, color=INK)
    ax.set_xlabel('5 因子計分（成立幾項）', color=MUT)
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
axs[0].set_ylabel('淨報酬', color=MUT)
fig.suptitle('T_ld 強勢池：分數越高，左尾越薄、平均越高（奇數 2005–2024-08）', x=.01, ha='left', fontsize=12, color=INK)
fig.text(.01, .005, '盒＝25～75 百分位，線＝10～90 百分位，橫線＝中位數，黑點＝平均。左尾：20 日 ≤ −15%、50 日 ≤ −20%。5 分只有 46 筆。', fontsize=8, color=MUT)
fig.tight_layout(rect=(0, .03, 1, .95)); fig.savefig(OUT / 'fig40_TLD五因子計分分布.png', dpi=150)
# 分辨力排序
R = pd.DataFrame([('R4 營收創高', 3.0, 1.79, 4.32), ('離 52 週高 ≤ 5%', 1.3, .63, 2.14), ('毛利率創高', 1.2, -.05, 2.29),
                  ('T_ld 10 日上升', .6, -.55, 2.00), ('散戶 1 月減少', .5, -.40, 1.28), ('階梯', .2, -.51, .76)], columns=['f', 'b', 'lo', 'hi'])[::-1]
LT = {'R4 營收創高': +1.7, '離 52 週高 ≤ 5%': -6.2, '毛利率創高': -0.0, 'T_ld 10 日上升': -1.7, '散戶 1 月減少': -6.3, '階梯': -8.7}
fig, ax = plt.subplots(figsize=(8.5, 3.8))
y = np.arange(len(R))
ax.errorbar(R.b, y, xerr=[R.b - R.lo, R.hi - R.b], fmt='o', color=BLUE, ecolor=LB, elinewidth=4, capsize=0, ms=7)
for yi, (f, b, lo, hi) in zip(y, R.itertuples(index=False)):
    ax.text(hi + .12, yi, f'{b:+.1f} 點　左尾 {LT[f]:+.1f} 點', va='center', fontsize=9, color=INK)
ax.axvline(0, color=MUT, lw=.8, ls=':'); ax.set_yticks(y); ax.set_yticklabels(R.f)
ax.set_xlabel('50 日超額差（成立 − 不成立；同日去均值、同時控制其他 5 項；線＝年區塊 95% 區間）', color=MUT, fontsize=9)
ax.set_xlim(-1, 6.2)
ax.set_title('分辨力排序：只有營收創高和離高點近的區間不含 0', loc='left', fontsize=11, color=INK)
for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / 'fig41_TLD因子分辨力排序.png', dpi=150)
print('ok')
