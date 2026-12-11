# 觀察（觀察期，奇數）：價差％ × 波動％ 同一分類，10／20／60 日超額效率（超額 ÷ 持有天數）；標出使用者階梯與降權點
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.patches import Rectangle
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
um = wb._mask(wb.universe(min_amt_q=0.2)); C = d.C
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
HS = (10, 20, 60); F = {h: wb._fwd(h) for h in HS}; Bm = {h: np.nanmean(np.where(um, F[h], np.nan), axis=1) for h in HS}
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); rows = []
for t in idx:
    js = np.nonzero(um[t] & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(F[60][t]))[0]
    for j in js: rows.append([t, j, SP[t, j], AP[t, j]] + [F[h][t, j] - Bm[h][t] for h in HS] + [F[h][t, j] - 0.0077 for h in HS])
D = pd.DataFrame(rows, columns=['t', 'j', 'sp', 'atr'] + [f'x{h}' for h in HS] + [f'r{h}' for h in HS]); D['date'] = d.dates[D.t]
SB = [-999, -10, 0, 5, 10, 20, 30, 50, 999]; SL = ['< −10%', '−10～0', '0～5', '5～10', '10～20', '20～30', '30～50', '50%+']
AB = [0, 1.80, 2.50, 3.24, 4.26, 99]; AL = [f'V{i}' for i in range(1, 6)]     # 與 spread_vol_grid.py 相同切點
D['價差帶'] = pd.cut(D.sp, SB, labels=SL); D['波動'] = pd.cut(D.atr, AB, labels=AL)
STAIR = [('10～20', 'V1'), ('10～20', 'V2'), ('20～30', 'V2'), ('30～50', 'V2'), ('30～50', 'V3')]; DOTS = [('5～10', 'V1'), ('30～50', 'V4')]
key = list(zip(D.價差帶.astype(str), D.波動.astype(str)))
D_dump = None
D['組'] = ['階梯' if k in STAIR else ('降權點' if k in DOTS else '其他') for k in key]
n = D.pivot_table(index='價差帶', columns='波動', values='x10', aggfunc='size', observed=True)
L_ = ['# 價差％ × 波動％：10／20／60 日超額效率（奇數、股池全部、每月第一個交易日 2005-01～2024-08；效率＝平均超額 ÷ 持有天數，bp／日）\n']
INK, INK2 = '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 8.5, 'axes.titlesize': 10})
cm = LinearSegmentedColormap.from_list('div', ['#f47230', '#f3f3f3', '#257de0']); cm.set_bad('#ffffff')
fig, ax = plt.subplots(1, 3, figsize=(16, 5.6))
for a, h in zip(ax, HS):
    m = D.pivot_table(index='價差帶', columns='波動', values=f'x{h}', aggfunc='mean', observed=True)
    s = D.pivot_table(index='價差帶', columns='波動', values=f'x{h}', aggfunc='std', observed=True)
    eff = m / h * 1e4; ir = m / s
    L_ += [f'\n## {h} 日：效率（bp／日）\n' + eff.to_markdown(floatfmt='.1f'), f'\n{h} 日：平均超額\n' + m.to_markdown(floatfmt='.3f'), f'\n{h} 日：超額 ÷ 標準差\n' + ir.to_markdown(floatfmt='.3f')]
    v = eff.to_numpy(float); nn = n.reindex(index=eff.index, columns=eff.columns).to_numpy(float)
    vc = np.ma.masked_invalid(np.where(nn < 150, np.nan, v)); lim = 12
    a.imshow(vc, cmap=cm, norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
    for i in range(v.shape[0]):
        for k in range(v.shape[1]):
            if not np.isfinite(v[i, k]): continue
            small = nn[i, k] < 150; dark = (not small) and abs(v[i, k]) > 8; col = INK2 if small else ('white' if dark else INK)
            a.text(k, i - 0.12, f'{v[i, k]:+.1f}' + ('*' if small else ''), ha='center', va='center', fontsize=9, color=col, fontweight='bold' if not small else 'normal')
            a.text(k, i + 0.25, f'{m.to_numpy()[i, k] * 100:+.1f}%｜{ir.to_numpy()[i, k]:+.2f}', ha='center', va='center', fontsize=6.3, color='white' if dark else INK2)
    rows_ = list(eff.index); cols_ = list(eff.columns)
    for (sp, vv) in STAIR: a.add_patch(Rectangle((cols_.index(vv) - .5, rows_.index(sp) - .5), 1, 1, fill=False, ec='#e0393e', lw=2.2))
    for (sp, vv) in DOTS: a.add_patch(Rectangle((cols_.index(vv) - .5, rows_.index(sp) - .5), 1, 1, fill=False, ec='#e0393e', lw=1.6, ls='--'))
    a.set_xticks(range(5), [f'{c}\n{lo:.1f}～{hi:.1f}%' if hi < 90 else f'{c}\n> {lo:.1f}%' for c, lo, hi in zip(AL, AB[:-1], AB[1:])], fontsize=7)
    a.set_yticks(range(len(rows_)), rows_, fontsize=8); a.set_title(f'{h} 日超額效率（bp／日）'); a.set_xlabel('每日波動（ATR％，左＝低）')
ax[0].set_ylabel('價差％（EMA12−EMA200）÷EMA200')
fig.suptitle('價差％ × 每日波動％：10／20／60 日超額效率｜紅實框＝階梯、紅虛框＝降權點｜奇數代碼、股池全部、每月第一個交易日 2005-01～2024-08', fontsize=11, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, '大字＝平均超額 ÷ 持有天數（bp／日，1bp＝0.01%）；小字＝平均超額｜超額 ÷ 標準差。隔日開盤進；超額＝減同日股池同窗平均（未扣成本）。* ＝筆數 < 150（不上色）。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.93)); fig.savefig('out_tld6/圖5_效率_三期.png', dpi=140)
for a_, h in zip(ax, HS):
    ext = a_.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).expanded(1.04, 1.06)
    fig.savefig(f'out_tld6/圖5_效率_{h}日.png', dpi=150, bbox_inches=ext)
# 組合統計
def agg(g):
    o = {'筆數': len(g), '每月檔數': g.groupby('t').size().mean()}
    for h in HS:
        o[f'{h}日超額'] = g[f'x{h}'].mean(); o[f'{h}日效率bp'] = g[f'x{h}'].mean() / h * 1e4; o[f'{h}日淨勝率'] = (g[f'r{h}'] > 0).mean()
    o['60日跌>20%'] = (g.r60 <= -0.2).mean(); o['60日漲>30%'] = (g.r60 >= 0.3).mean()
    for h in (20, 60): o[f'2005–15 {h}日'] = g[g.date <= '2015-12-31'][f'x{h}'].mean(); o[f'2016–24 {h}日'] = g[g.date >= '2016-01-01'][f'x{h}'].mean()
    return pd.Series(o)
G = D.groupby('組').apply(agg).reindex(['階梯', '降權點', '其他'])
G.loc['階梯＋降權點'] = agg(D[D.組 != '其他'])
L_.append('\n## 階梯／降權點／其他\n' + G.T.to_markdown(floatfmt='.4f'))
txt = '\n'.join(L_); print('\n'.join(L_[-1:])); open('out_tld6/結果_效率.md', 'w').write(txt)
for h in HS: print(h, '效率最高 5 格（n ≥ 150）：', ', '.join(f'{i}/{c} {v:+.1f}' for (i, c), v in (D.pivot_table(index='價差帶', columns='波動', values=f'x{h}', aggfunc='mean', observed=True) / h * 1e4).where(n >= 150).stack().sort_values(ascending=False).head(5).items()))

D.to_pickle('/home/claude/tw-screener/lab/cache/spread_vol_eff.pkl')
