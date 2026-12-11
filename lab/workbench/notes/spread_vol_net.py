# 觀察：價差％ × 波動％ 分類的淨報酬（扣來回 0.77%）比較 10／20／60 日
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D = pd.read_pickle('/home/claude/tw-screener/lab/cache/spread_vol_eff.pkl')
HS = (10, 20, 60); YR = 245
def agg(g):
    o = {'筆數': len(g)}
    for h in HS:
        r = g[f'r{h}']; o[f'{h}日淨報酬'] = r.mean(); o[f'{h}日淨中位'] = r.median(); o[f'{h}日淨勝率'] = (r > 0).mean()
        o[f'{h}日每日淨效率bp'] = r.mean() / h * 1e4; o[f'{h}日連續滾動年化'] = (1 + r.mean()) ** (YR / h) - 1
    o['同期股池平均 60日淨'] = (g.r60 - g.x60).mean()
    return pd.Series(o)
G = D.groupby('組').apply(agg).reindex(['階梯', '降權點', '其他']); G.loc['股池全部'] = agg(D)
cells = D.groupby(['價差帶', '波動'], observed=True).apply(agg); cells = cells[cells.筆數 >= 150]
best = cells.sort_values('60日每日淨效率bp', ascending=False).head(8)
L_ = ['# 淨報酬比較（扣來回 0.77%；奇數、每月第一個交易日 2005-01～2024-08；隔日開盤進）\n', G.T.to_markdown(floatfmt='.4f'),
      '\n## 60 日每日淨效率最高 8 格（n ≥ 150）\n', best[[c for c in best.columns if '效率' in c or '淨報酬' in c or '勝率' in c] + ['筆數']].to_markdown(floatfmt='.4f')]
txt = '\n'.join(L_); print(txt); open('out_tld6/結果_淨報酬.md', 'w').write(txt)
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(1, 3, figsize=(14, 4)); grp = ['階梯', '降權點', '其他', '股池全部']; col = [BLUE, '#7fb2ee', GRAY, ORANGE]; x = np.arange(3); w = .2
for a, (key, ttl, mul, fm) in zip(ax, [('淨報酬', '每筆平均淨報酬（%）', 100, '{:+.1f}'), ('每日淨效率bp', '每日淨效率（bp／日）', 1, '{:+.1f}'), ('淨勝率', '淨勝率（%）', 100, '{:.0f}')]):
    for k, g in enumerate(grp):
        v = [G.loc[g, f'{h}日{key}'] * mul for h in HS]; a.bar(x + (k - 1.5) * w, v, w * .92, color=col[k], label=g)
        for xi, vi in zip(x + (k - 1.5) * w, v): a.text(xi, vi + (abs(max(v)) * .02 if vi >= 0 else -abs(max(v)) * .02), fm.format(vi), ha='center', va='bottom' if vi >= 0 else 'top', fontsize=6.5, color=INK)
    a.axhline(0 if key != '淨勝率' else 50, color=INK2, lw=.8, ls='-' if key != '淨勝率' else '--'); a.set_xticks(x, ['10 日', '20 日', '60 日']); a.set_title(ttl)
    a.grid(axis='y', color='#f0f0f0', lw=.6); a.set_axisbelow(True)
ax[0].legend(frameon=False, fontsize=7.5)
fig.suptitle('淨報酬（扣來回成本 0.77%）：持有 10／20／60 日｜價差％ × 波動％ 階梯 vs 其他｜奇數代碼、每月第一個交易日 2005-01～2024-08', fontsize=10.5, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig('out_tld6/圖6_淨報酬.png', dpi=140)
