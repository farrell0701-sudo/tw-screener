# 隨機抽 10 個樣本畫 K 線（型態：收盤 > 期間最高收盤；突破當日收盤進場）
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); P = d.P
raw = {k: np.asarray(P[k], np.float64) for k in ('O', 'H', 'L', 'C')}; Vr = np.asarray(P['V'], np.float64) / 1000
WR = np.asarray(wb.f('wr', n=50).a, np.float64)
A = pd.read_pickle('/home/claude/tw-screener/lab/cache/breakout_hold_short.pkl')
A = A[(A.定義 == '型態（收盤 > 期間最高收盤）') & A['收20'].notna()].copy(); A['b'] = A.t - A.整理天數 - 1
S = A.sample(10, random_state=20261211).sort_values('date')
OUT = __import__('pathlib').Path('/home/claude/tw-screener/lab/workbench/notes/out_breakout_hold/samples'); OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9})
RED, GRN, INK2 = '#e0393e', '#1f9d55', '#666666'
rows = []
for k, (t, j, b, r20) in enumerate(zip(S.t, S.j, S.b, S['收20']), 1):
    lo, hi = max(0, b - 40), min(d.T - 1, t + 25); ix = np.arange(lo, hi + 1)
    ix = ix[np.isfinite(raw['C'][ix, j]) & (raw['C'][ix, j] > 0)]; x = np.arange(len(ix)); pos = {v: i for i, v in enumerate(ix)}
    O, H, L, C = (raw[q][ix, j] for q in ('O', 'H', 'L', 'C'))
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.6), sharex=True, gridspec_kw={'height_ratios': [3.2, 1, 1]})
    a = ax[0]
    for i in x:
        col = RED if C[i] >= O[i] else GRN
        a.vlines(i, L[i], H[i], color=col, lw=.8); a.add_patch(Rectangle((i - .32, min(O[i], C[i])), .64, max(abs(C[i] - O[i]), 1e-6 * C[i]), color=col))
    cs = pd.Series(raw['C'][:, j]).ffill()
    for n, cc in ((20, '#f4b400'), (50, '#7a52c7')):
        m = cs.rolling(n).mean().to_numpy()[ix]; a.plot(x, m, color=cc, lw=1, label=f'MA{n}')
    pb, pt = pos[b], pos[t]; lowb = raw['L'][b, j]
    a.axvspan(pb - .5, pb + .5, color='#257de0', alpha=.15); a.axvspan(pb + .5, pt - .5, color='#9c9c9c', alpha=.12); a.axvspan(pt - .5, pt + .5, color='#f47230', alpha=.2)
    a.hlines(lowb, pb, pt, color='#257de0', ls='--', lw=1); a.text(pb, lowb, ' 強 K 低點', va='top', fontsize=8, color='#257de0')
    ex = min(pt + 20, len(x) - 1); a.axvline(ex, color=INK2, ls=':', lw=1); a.text(ex, a.get_ylim()[1], ' 第 20 日', va='top', fontsize=8, color=INK2)
    a.annotate('強 K', (pb, H[pb]), xytext=(0, 12), textcoords='offset points', ha='center', fontsize=8, color='#257de0', arrowprops=dict(arrowstyle='-', color='#257de0'))
    a.annotate('進場（收盤）', (pt, H[pt]), xytext=(0, 14), textcoords='offset points', ha='center', fontsize=8, color='#f47230', arrowprops=dict(arrowstyle='-', color='#f47230'))
    a.legend(frameon=False, fontsize=8, loc='upper left'); a.grid(color='#eeeeee', lw=.6)
    w = -WR[ix, j]; ax[1].plot(x, w, color='#e0393e', lw=1.2); ax[1].axhline(-50, color=INK2, ls='--', lw=.8); ax[1].set_ylim(-100, 0); ax[1].set_ylabel('威廉50', fontsize=8)
    ax[2].bar(x, Vr[ix, j], color=[RED if C[i] >= O[i] else GRN for i in x], width=.7); ax[2].set_ylabel('量(張)', fontsize=8)
    tk = x[::10]; ax[2].set_xticks(tk, [d.dates[ix[i]].strftime('%Y-%m-%d') for i in tk], fontsize=7.5)
    for z in ax: z.spines[['top', 'right']].set_visible(False)
    nm = f'{d.sid[j]} {d.name[j]}'
    fig.suptitle(f'樣本 {k}：{nm}｜強 K {d.dates[b]:%Y-%m-%d}、整理 {pt - pb - 1} 日、突破 {d.dates[t]:%Y-%m-%d}｜20 日報酬（扣成本、還原）{r20:+.1%}', fontsize=10, x=0.01, ha='left')
    fig.text(0.01, 0.005, '未還原價。藍底＝強 K、灰底＝整理、橘底＝再創高（收盤進場）、虛線＝強 K 低點、點線＝持有第 20 日。', fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96)); fn = OUT / f'樣本{k:02d}_{d.sid[j]}.png'; fig.savefig(fn, dpi=130); plt.close(fig)
    rows.append((k, nm, f'{d.dates[b]:%Y-%m-%d}', pt - pb - 1, f'{d.dates[t]:%Y-%m-%d}', f'{r20:+.1%}', fn.name))
print(pd.DataFrame(rows, columns=['樣本', '股票', '強K', '整理日', '突破', '20日', '檔名']).to_markdown(index=False))
