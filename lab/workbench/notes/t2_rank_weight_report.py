import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = pd.read_pickle('/home/claude/tw-screener/lab/cache/t2_rank_weight.pkl').reset_index(drop=True)
NM = {'tld': '只用 T_ld', 'both': '各半（定版）', 'dtld': '只用 ΔT_ld10', 'random': '隨機（對照）'}; order = ['tld', 'both', 'dtld', 'random']
def agg(g): return pd.Series({'筆數': len(g), '平均': g.ret.mean(), '中位': g.ret.median(), '勝率': (g.ret > 0).mean(), '跌≤−10%': (g.ret <= -0.1).mean(), '漲≥+20%': (g.ret >= 0.2).mean(),
                              '持有日': g.hold.mean(), '進場差比': g.差比.median(), '進場20日漲幅': g.r20.median(), '進場T_ld': g.tld.median(), '進場ΔT_ld10': g.dtld.median(),
                              '2005–15': g[g.d0 <= '2015-12-31'].ret.mean(), '2016–24': g[g.d0 >= '2016-01-01'].ret.mean()})
A = D.groupby('xr').apply(agg).reindex(order); A.index = [NM[i] for i in A.index]
L_ = ['# T2 排名權重：逐筆交易（奇數代碼、進場 2005-01～2024-08、20 路徑去重、原出場、扣成本）\n', A.to_markdown(floatfmt='.3f')]
D['熱'] = pd.qcut(D.r20.rank(method='first'), 3, labels=['20日漲少', '中', '20日漲多'])
L_.append('\n## 各版本內，進場時 20 日漲幅三分位（全部版本共用切點）的每筆平均\n' + D.pivot_table(index='xr', columns='熱', values='ret', aggfunc='mean', observed=True).reindex(order).rename(index=NM).to_markdown(floatfmt='.3f'))
L_.append('\n## 筆數占比\n' + pd.crosstab(D.xr, D.熱, normalize='index').reindex(order).rename(index=NM).to_markdown(floatfmt='.2f'))
txt = '\n'.join(L_); print(txt); open('out_updown/結果_T2排名權重.md', 'w').write(txt)
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9)); x = np.arange(4); col = [BLUE, '#7fb2ee', ORANGE, GRAY]
for a, (c, ttl, fm) in zip(ax, [('平均', '每筆平均報酬（%）', '{:+.2f}'), ('進場20日漲幅', '進場前 20 日漲幅中位數（%）', '{:.1f}'), ('持有日', '平均持有日', '{:.1f}')]):
    v = A[c] * (100 if c != '持有日' else 1); a.bar(x, v, .6, color=col)
    for xi, vi in zip(x, v): a.text(xi, vi + abs(v).max() * .02, fm.format(vi), ha='center', fontsize=8, color=INK)
    a.set_xticks(x, A.index, fontsize=8); a.set_title(ttl); a.grid(axis='y', color='#eeeeee', lw=.6); a.set_axisbelow(True)
fig.suptitle('T2 排名改用不同權重：逐筆交易（奇數代碼、進場 2005-01～2024-08、扣成本）', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig('out_updown/圖4_T2排名權重.png', dpi=140)
