# 觀察（觀察期，奇數代碼，事件 2005-01～2024-08）：T_ld 由負轉正、轉正且斜率 > x、首次 > y 的訊號層資訊
# 「由負轉正」：前 20 個交易日 T_ld 皆 < 0（真正離開空頭），當日 ≥ 0；同一循環（直到再出現連續 20 日 < 0）每個條件只記一次
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
U = wb.universe(min_amt_q=0.2); um = wb._mask(U)
TL = np.asarray(wb.f('tld').a, np.float64); S5 = TL - np.vstack([np.full((5, N), np.nan), TL[:-5]])
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-08-15'), 'right')
YS = (1, 2, 3, 5)
rows = []
for j in np.nonzero(d.parity == 1)[0]:
    tl = TL[:, j]; neg = 0; armed = False; got = set()
    for t in range(T):
        x = tl[t]
        if not np.isfinite(x): continue
        if x < 0:
            neg += 1
            if neg >= 20: armed, got = True, set()
            continue
        if armed:
            if 'cross' not in got and neg >= 20:
                got.add('cross')
                if BEG <= t < END and um[t, j]: rows.append((t, j, '轉正', S5[t, j]))
            for y in YS:
                if f'y{y}' not in got and x >= y:
                    got.add(f'y{y}')
                    if BEG <= t < END and um[t, j]: rows.append((t, j, f'首次 ≥ {y}', S5[t, j]))
        neg = 0
E = pd.DataFrame(rows, columns=['t', 'j', '事件', '斜率5'])
HS = (5, 10, 20, 60)
for h in HS:
    r = wb._fwd(h); rnd = np.nanmean(np.where(um, r, np.nan), axis=1)
    E[f'r{h}'] = r[E.t, E.j] - 0.0077; E[f'x{h}'] = r[E.t, E.j] - rnd[E.t]
E = E.dropna(subset=['x20']); E['date'] = d.dates[E.t]
tr_ = d.taiex_tr; ma = pd.Series(tr_).rolling(200).mean().to_numpy(); E['大盤多頭'] = np.r_[False, (tr_ > ma)[:-1]][E.t]
# 對照：同水準但不是首次（每月第一個交易日，T_ld 落在 [y, y+1)），以及 T_ld 在 [0, 0.5)
idx = wb._sample_idx('2005-01-01', '2024-08-15', 'M'); ctrl = []
for lo, hi, nm in [(0, 0.5, '轉正'), (1, 2, '首次 ≥ 1'), (2, 3, '首次 ≥ 2'), (3, 4, '首次 ≥ 3'), (5, 6, '首次 ≥ 5')]:
    for h in HS:
        r = wb._fwd(h); rnd = np.nanmean(np.where(um, r, np.nan), axis=1)
        m = um[idx] & (TL[idx] >= lo) & (TL[idx] < hi) & (d.parity == 1)[None, :]
        v = (r[idx] - rnd[idx][:, None])[m]; ctrl.append((nm, h, np.nanmean(v), np.isfinite(v).sum()))
CT = pd.DataFrame(ctrl, columns=['事件', 'h', '同水準對照超額', 'n']).pivot(index='事件', columns='h', values='同水準對照超額')
def agg(g):
    o = {'筆數': len(g)}
    for h in HS:
        mon = g.groupby(g.date.dt.to_period('M'))[f'x{h}'].mean(); o[f'{h}日超額'] = g[f'x{h}'].mean(); o[f'{h}日t'] = mon.mean() / (mon.std() / np.sqrt(len(mon)))
    o['20日勝率(淨)'] = (g.r20 > 0).mean(); o['20日跌≤−10%'] = (g.r20 <= -0.1).mean(); o['20日漲≥+15%'] = (g.r20 >= 0.15).mean()
    o['2005–15 20日'] = g[g.date <= '2015-12-31'].x20.mean(); o['2016–24 20日'] = g[g.date >= '2016-01-01'].x20.mean()
    return pd.Series(o)
order = ['轉正'] + [f'首次 ≥ {y}' for y in YS]
L_ = ['# T_ld 轉正／斜率／首次 ≥ y（奇數，事件 2005-01～2024-08；隔日開盤進；超額＝減同日股池平均，未扣成本；勝率與尾部為扣成本淨報酬）\n',
      '## 各事件\n' + E.groupby('事件').apply(agg).reindex(order).to_markdown(floatfmt='.3f'),
      '\n## 同水準對照（每月取樣、T_ld 已在該區間，不論是否首次）超額\n' + CT.reindex(order).to_markdown(floatfmt='.4f')]
X = E[E.事件 == '轉正'].copy(); rows2 = []
for x in (None, 0.5, 1.0, 1.5, 2.5):
    g = X if x is None else X[X.斜率5 > x]; s = agg(g); s.name = '全部轉正' if x is None else f'斜率5 > {x}'; rows2.append(s)
L_.append('\n## 轉正 × 5 日斜率門檻\n' + pd.DataFrame(rows2).to_markdown(floatfmt='.3f'))
X['斜率Q'] = pd.qcut(X.斜率5.rank(method='first'), 5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])
L_.append('\n## 轉正 × 斜率五分位\n' + X.groupby('斜率Q', observed=True).apply(agg).to_markdown(floatfmt='.3f'))
L_.append('\n## 大盤多空（前一日報酬指數在 200 日線上＝多頭）\n' + E.groupby(['事件', '大盤多頭']).apply(agg)[['筆數', '20日超額', '20日t', '60日超額', '60日t']].reindex(order, level=0).to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt)
import os; os.makedirs('out_tld_cross', exist_ok=True); open('out_tld_cross/結果.md', 'w').write(txt); E.to_pickle('/home/claude/tw-screener/lab/cache/tld_cross.pkl')
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
A_ = E.groupby('事件').apply(agg).reindex(order); x = np.arange(len(order)); w = .38
for k, h in enumerate((20, 60)):
    a = ax[k]; a.bar(x - w / 2, A_[f'{h}日超額'] * 100, w, color=BLUE, label='事件（首次）'); a.bar(x + w / 2, CT.reindex(order)[h] * 100, w, color=GRAY, label='同水準、不限首次（對照）')
    for xi, v, tt in zip(x - w / 2, A_[f'{h}日超額'] * 100, A_[f'{h}日t']): a.text(xi, v + (.05 if v >= 0 else -.05), f'{v:+.2f}\nt{tt:.1f}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=6.8, color=INK)
    a.axhline(0, color=INK2, lw=.8); a.set_xticks(x, order, fontsize=8); a.set_title(f'{h} 日超額（%，未扣成本）'); lo_, hi_ = a.get_ylim(); a.set_ylim(min(lo_, 0) * 1.4 - .2, hi_ * 1.4)
    if k == 0: a.legend(frameon=False, fontsize=7.5, loc='upper left')
SQ = X.groupby('斜率Q', observed=True).apply(agg); a = ax[2]; xq = np.arange(5)
a.plot(xq, SQ['20日超額'] * 100, '-o', color=BLUE, lw=2, label='20 日超額'); a.plot(xq, SQ['60日超額'] * 100, '-o', color=ORANGE, lw=2, label='60 日超額')
a.axhline(0, color=INK2, lw=.8); a.set_xticks(xq, [f'{q}\n{v:.2f}' for q, v in zip(SQ.index, X.groupby("斜率Q", observed=True).斜率5.median())], fontsize=7.5)
a.set_title('「轉正」依當日 5 日斜率五分位（x 軸下為中位數）'); a.legend(frameon=False, fontsize=7.5)
for a in ax: a.grid(axis='y', color='#eeeeee', lw=.6); a.set_axisbelow(True)
fig.suptitle('T_ld 由負轉正（前 20 日皆 < 0）、首次 ≥ y：之後超額 vs 同水準對照', fontsize=11, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, '奇數代碼、事件 2005-01～2024-08；隔日開盤進場；超額＝減同日股池平均（未扣成本 0.77%）。對照＝每月第一個交易日 T_ld 落在同一區間的股票。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.92)); fig.savefig('out_tld_cross/圖_轉正.png', dpi=140)
