# 奇＋偶合併的完整二維圖（M-476 同口徑快取；偶數已在 M-476 用過格子層級，非新用）
import numpy as np, pandas as pd, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
D = pd.read_pickle('/home/claude/tw-screener/lab/cache/M476.pkl'); D['期'] = np.where(D.date < '2016-01-01', '2005–15', '2016–24')
SL = ['< −10%', '−10～0', '0～5', '5～10', '10～20', '20～30', '30～50', '50%+']; VL = ['V1\n<1.80', 'V2\n1.80～2.50', 'V3\n2.50～3.24', 'V4\n3.24～4.26', 'V5\n>4.26']
STAIR = {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}
def pv(S, f): return S.pivot_table(index='p', columns='w', values='x60', aggfunc=f).reindex(index=range(8), columns=range(5))
n = pv(D, 'size'); m = pv(D, 'mean'); lt = D.pivot_table(index='p', columns='w', values='ltail', aggfunc='mean').reindex(index=range(8), columns=range(5))
rt = D.assign(rt=(D.r60 >= .3).astype(float)).pivot_table(index='p', columns='w', values='rt', aggfunc='mean').reindex(index=range(8), columns=range(5))
mo, me = pv(D[D.par == 1], 'mean'), pv(D[D.par == 0], 'mean'); m1, m2 = pv(D[D.期 == '2005–15'], 'mean'), pv(D[D.期 == '2016–24'], 'mean')
agree = (np.sign(mo) == np.sign(me)) & (np.sign(m1) == np.sign(m2))
txt = '# 奇＋偶合併二維圖（每月第一個交易日 2005-01～2024-08；超額減全股池同窗平均）\n'
for nm, M in (('60 日超額', m), ('左尾 ≤−20%', lt), ('右尾 ≥+30%', rt), ('筆數', n), ('奇數', mo), ('偶數', me), ('2005–15', m1), ('2016–24', m2)):
    txt += f'\n## {nm}\n' + M.set_axis(SL).set_axis([v.split(chr(10))[0] for v in VL], axis=1).to_markdown(floatfmt='.3f') + '\n'
open('out_div/結果_合併二維圖.md', 'w').write(txt); print(txt)
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 11})
fig, ax = plt.subplots(1, 3, figsize=(19, 7.2), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
def draw(a, M, cmap, norm, fmt, title, mask=None, sub=None):
    V = M.to_numpy()[::-1]; Nn = n.to_numpy()[::-1]; ok = Nn >= 100
    a.imshow(np.where(ok, V, np.nan), cmap=cmap, norm=norm, aspect='auto')
    for (y, x), v in np.ndenumerate(V):
        if not ok[y, x]: a.text(x, y, '樣本\n不足', ha='center', va='center', fontsize=7, color='#999'); continue
        s = fmt.format(v)
        if sub is not None: s += '\n' + sub[y, x]
        weak = mask is not None and not mask.to_numpy()[::-1][y, x]
        a.text(x, y, s, ha='center', va='center', fontsize=8.5 if sub is None else 7.8, color='#888' if weak else '#111', fontweight='normal' if weak else 'bold')
    for si, ai in STAIR: a.add_patch(plt.Rectangle((ai - .5, 7 - si - .5), 1, 1, fill=False, ec='#111', lw=2))
    a.add_patch(plt.Rectangle((-.5, 7 - 7 - .5), 2, 4, fill=False, ec='#257de0', lw=2.2, ls='--'))
    a.set_xticks(range(5)); a.set_xticklabels(VL, fontsize=8); a.set_yticks(range(8)); a.set_yticklabels(SL[::-1]); a.set_title(title)
sub = np.array([[f'n={int(n.iloc[7 - y, x]) if np.isfinite(n.iloc[7 - y, x]) else 0:,}\n奇{mo.iloc[7 - y, x] * 100:+.1f} 偶{me.iloc[7 - y, x] * 100:+.1f}' if np.isfinite(mo.iloc[7 - y, x]) and np.isfinite(me.iloc[7 - y, x]) else '' for x in range(5)] for y in range(8)])
draw(ax[0], m * 100, 'RdBu', TwoSlopeNorm(0, -4, 6), '{:+.1f}%', '60 日超額（奇＋偶；粗體＝奇偶同號且兩期同號）', agree, sub)
ax[0].set_ylabel('價差％（EMA12−EMA200）÷ EMA200')
draw(ax[1], lt * 100, 'Reds', plt.Normalize(0, 25), '{:.1f}%', '左尾：60 日報酬 ≤ −20% 的比例')
draw(ax[2], rt * 100, 'Blues', plt.Normalize(0, 20), '{:.1f}%', '右尾：60 日報酬 ≥ +30% 的比例')
fig.suptitle(f'價差％ × ATR％ 二維圖（奇數＋偶數合併，{len(D):,} 筆；每月第一個交易日 2005-01～2024-08）', x=.01, ha='left', fontsize=13)
fig.text(.01, .01, '黑框＝原階梯（奇數圈選，M-476 偶數確認大結構）；藍虛線＝簡化版「價差 ≥10%、ATR <2.5%」（O-061）。60 日超額＝隔日開盤進、60 日後開盤出，減同日全股池平均。偶數已在 M-476 以格子層級使用過，本圖不算新用確認資料。', fontsize=8.5, color='#555')
fig.tight_layout(rect=(0, .03, 1, .95)); fig.savefig('out_div/fig_grid_full.png', dpi=140)
