# 觀察（觀察期，奇數代碼）：T_ld ≈ 價差％ ÷ ATR％ 的拆解——6 與 8 的差別來自哪裡；T_ld × 價差變化的機制
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
um = wb._mask(wb.universe(min_amt_q=0.2)); C = d.C; TL = np.asarray(wb.f('tld').a, np.float64)
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
SP = (e12 - e200) / e200 * 100; AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
r120 = np.asarray(wb.f('ret', n=120).a, np.float64)
f60 = wb._fwd(60); b60 = np.nanmean(np.where(um, f60, np.nan), axis=1)
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); rows = []
for t in idx:
    js = np.nonzero(um[t] & (TL[t] >= 2) & np.isfinite(f60[t]) & np.isfinite(AP[t]))[0]
    for j in js: rows.append((t, j, TL[t, j], SP[t, j], AP[t, j], r120[t, j], f60[t, j] - b60[t], f60[t, j] - 0.0077))
D = pd.DataFrame(rows, columns=['t', 'j', 'tld', 'sp', 'atr', 'r120', 'x60', 'r60']); D['date'] = d.dates[D.t]
D['TL'] = pd.cut(D.tld, [2, 4, 5, 6, 7, 8, 9, 10, 12, 99], labels=['2–4', '4–5', '5–6', '6–7', '7–8', '8–9', '9–10', '10–12', '12+'])
agg = lambda g: pd.Series({'筆數': len(g), '60日超額': g.x60.mean(), '60日淨勝率': (g.r60 > 0).mean(), '跌>20%': (g.r60 <= -0.2).mean(), '漲>30%': (g.r60 >= 0.3).mean(),
                           '價差%中位': g.sp.median(), 'ATR%中位': g.atr.median(), '120日漲幅中位': g.r120.median()})
L_ = ['# T_ld 細分組（每月第一個交易日、T_ld ≥ 2、奇數、2005-01～2024-08）\n', D.groupby('TL', observed=True).apply(agg).to_markdown(floatfmt='.3f')]
# 同一 T_ld 帶內，依 ATR% 三分位（全樣本切點）
D['波動'] = pd.qcut(D.atr, 3, labels=['低波動', '中', '高波動'])
pv = D.pivot_table(index='TL', columns='波動', values='x60', aggfunc='mean', observed=True); pn = D.pivot_table(index='TL', columns='波動', values='x60', aggfunc='size', observed=True)
pl = D.pivot_table(index='TL', columns='波動', values='r60', aggfunc=lambda s: (s <= -0.2).mean(), observed=True)
L_ += ['\n## 60 日超額：T_ld 帶 × ATR% 三分位（切點 ' + ', '.join(f'{v:.2f}%' for v in D.atr.quantile([1 / 3, 2 / 3])) + '）\n', pv.to_markdown(floatfmt='.3f'), '\n筆數\n', pn.to_markdown(), '\n跌>20%\n', pl.to_markdown(floatfmt='.3f')]
# 同一價差帶內，T_ld 高（＝波動低）vs 低
D['價差帶'] = pd.cut(D.sp, [0, 10, 20, 30, 50, 999], labels=['0–10%', '10–20%', '20–30%', '30–50%', '50%+'])
pv2 = D.pivot_table(index='價差帶', columns='TL', values='x60', aggfunc='mean', observed=True)
L_ += ['\n## 60 日超額：價差％帶 × T_ld 帶（同樣價差下，T_ld 越高＝波動越低）\n', pv2.to_markdown(floatfmt='.3f')]
txt = '\n'.join(L_); print(txt); open('out_tld6/結果_拆解.md', 'w').write(txt); D.to_pickle('/home/claude/tw-screener/lab/cache/tld_decomp.pkl')
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3)); A_ = D.groupby('TL', observed=True).apply(agg); x = np.arange(len(A_))
a = ax[0]; a.bar(x, A_['60日超額'] * 100, .6, color=BLUE)
for xi, v in zip(x, A_['60日超額'] * 100): a.text(xi, v + .05, f'{v:+.2f}', ha='center', fontsize=7.5, color=INK)
b = a.twinx(); b.plot(x, A_['ATR%中位'], '-o', color=ORANGE, lw=2, label='ATR% 中位'); b.plot(x, A_['價差%中位'] / 10, '-o', color=GRAY, lw=2, label='價差% 中位 ÷10')
b.spines[['top']].set_visible(False); b.legend(frameon=False, fontsize=7.5, loc='upper left'); b.set_ylim(0, 6)
a.set_xticks(x, A_.index, fontsize=8); a.set_title('T_ld 細分組：60 日超額（藍條，%）與組成（右軸）'); a.set_xlabel('T_ld')
a = ax[1]
for k, (c, col) in enumerate(zip(['低波動', '中', '高波動'], ['#174f91', BLUE, '#9cc4f2'])): a.plot(np.arange(len(pv)), pv[c] * 100, '-o', color=col, lw=2, label=c)
a.axhline(0, color=INK2, lw=.8); a.set_xticks(np.arange(len(pv)), pv.index, fontsize=8); a.set_title('同一 T_ld 帶內，依 ATR% 三分位的 60 日超額（%）'); a.legend(frameon=False, fontsize=8); a.set_xlabel('T_ld')
for z in ax: z.grid(axis='y', color='#f0f0f0', lw=.6); z.set_axisbelow(True)
fig.suptitle('T_ld ≈ 價差％ ÷ ATR％：6 與 8 的差別從哪裡來｜奇數代碼、每月第一個交易日 2005-01～2024-08', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig('out_tld6/圖3_拆解.png', dpi=140)
