import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D, B, M = pd.read_pickle('/home/claude/tw-screener/lab/cache/div_more.pkl')
INK, INK2 = '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 10.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2})
fig, ax = plt.subplots(1, 3, figsize=(16, 5.2)); Q = ['Q1', 'Q2', 'Q3', 'Q4', 'Q5']
a = ax[0]
for g, c, lab in (('A 股價創高、價差未創高（弱中背離）', '#f47230', 'A 弱中背離'), ('C 兩者皆創高（無背離）', '#9c9c9c', 'C 無背離（加速）')):
    s = D[D.組 == g].groupby('速度', observed=True).x60.mean().reindex(Q) * 100; l = D[D.組 == g].groupby('速度', observed=True).r60.apply(lambda x: (x <= -.2).mean()).reindex(Q) * 100
    a.plot(Q, s, '-o', color=c, lw=2, label=f'{lab}：60 日超額'); a.plot(Q, l / 5, '--', color=c, lw=1.3, label=f'{lab}：左尾 ÷5')
a.axhline(0, color=INK2, lw=.7); a.set_xticklabels(['Q1 最慢\n<5.5%', 'Q2', 'Q3', 'Q4', 'Q5 最快\n>21.6%']); a.set_ylabel('%'); a.legend(frameon=False, fontsize=7.5)
a.set_title('① 創 60 日新高：依過去 20 日漲幅\n無背離的劣勢集中在「衝最快」那組')
a = ax[1]; order = ['<2%', '2~5%', '>5%']; t = B.groupby('距高', observed=True).agg(x=('x60', 'mean'), l=('r60', lambda s: (s <= -.2).mean()), n=('x60', 'size')).reindex(order)
x = np.arange(3); a.bar(x - .2, t.x * 100, .38, color='#257de0', label='60 日超額'); a.bar(x + .2, t.l * 100, .38, color='#f47230', label='左尾 ≤−20%')
for xx, n in zip(x, t.n): a.text(xx, -1.2, f'n={n}', ha='center', fontsize=8, color=INK2)
a.axhline(D[D.組.str.startswith('A ')].x60.mean() * 100, color='#257de0', ls=':', lw=1); a.text(2.45, D[D.組.str.startswith('A ')].x60.mean() * 100, ' A 組', color='#257de0', fontsize=8, va='center')
a.set_xticks(x); a.set_xticklabels([f'距 60 日高 {o}' for o in order]); a.set_ylim(-2, 17); a.legend(frameon=False, fontsize=8)
a.set_title('② B：價差創高、股價沒創高\n股價已離高點越遠越差（價差落後股價）')
a = ax[2]; QL = ['Q1 最慢', 'Q2', 'Q3', 'Q4', 'Q5 最快']
for pos, c in (('階梯', '#257de0'), ('其他', '#9c9c9c')):
    g = M[M.位置 == pos]; s = g.groupby('速度').x60.mean().reindex(QL) * 100; l = g.groupby('速度').r60.apply(lambda x: (x <= -.2).mean()).reindex(QL) * 100
    a.plot(QL, s, '-o', color=c, lw=2, label=f'{pos}：60 日超額'); a.plot(QL, l / 5, '--', color=c, lw=1.3, label=f'{pos}：左尾 ÷5')
a.axhline(0, color=INK2, lw=.7); a.legend(frameon=False, fontsize=7.5); a.set_ylabel('%')
a.set_title('④ 每月取樣：依 20 日漲幅（各自五分位）\n階梯內衝得快不吃虧，階梯外兩端左尾都厚')
fig.suptitle('O-048 延伸：加速、背離、落後與階梯｜奇數代碼、2005-01～2024-08', fontsize=11.5, x=.01, ha='left', color=INK)
fig.text(.01, .005, '左尾＝60 日報酬 ≤ −20% 的比例（虛線，縮小 5 倍與超額同軸）；隔日開盤進場、漲停鎖死剔除；①② 為同檔 20 日一筆的事件，④ 為每月第一個交易日。', fontsize=8, color=INK2)
fig.tight_layout(rect=(0, .03, 1, .93)); fig.savefig('out_div/fig_div_more.png', dpi=140)
