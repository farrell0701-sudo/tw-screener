"""O-215 圖：盤整突破＋順勢（抱 5 根）每筆淨報酬分布；圖輸出到 lab/cache（不入庫）"""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from txf_h1_shapes import data; from txf_h1_squeeze import ev, LAB
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False, 'font.size': 12}); INK, MUT, GRID, BLUE, ORG = '#191919', '#666666', '#e6e6e6', '#257de0', '#f47230'
S = [('all', 19, '2017/5～2020 全日盤', .1, 1.4), ('day', 5, '2011～2016 日盤', .2, 2.8)]; Z = {}
for k, day, *_ in S: pool = []; E = ev(data(k), day, pool=pool); E['net'] = E.r - (3.6 / E.raw + 4e-5) * 100; Z[k] = (E, pool)
def hist(ax, v, bw, lim, col, pool=None, lab=True):
    e = np.arange(-lim - bw, lim + bw * 1.5, bw); c = lambda x: np.clip(x, e[0] + bw / 2, e[-1] - bw / 2); h = np.histogram(c(v), e)[0] / len(v) * 100; m = (e[:-1] + e[1:]) / 2; ax.bar(m, h, bw * .86, color=col, zorder=3)
    if pool is not None: g = sum(np.histogram(c(p), e)[0] / len(p) for p in pool) / len(pool) * 100; ax.stairs(g, e, color=INK, lw=1.5, zorder=4)
    else: g = h * 0
    ax.axvline(0, color=MUT, lw=1, zorder=2); ax.grid(axis='y', color=GRID, lw=1, zorder=0); ax.set_axisbelow(True); [ax.spines[s].set_visible(False) for s in ('top', 'right', 'left')]; ax.spines['bottom'].set_color(MUT); ax.tick_params(length=0, colors=MUT); tk = np.array([-1, -.5, 0, .5, 1]) * (lim / 1.4); ax.set_xticks([m[0], *tk, m[-1]]); ax.set_xticklabels([f'≤−{lim:g}', *[f'{t:+.1f}'.replace('-', '−') if t else '0' for t in tk], f'≥+{lim:g}']); top = max(h.max(), g.max()); ax.set_ylim(0, top * 1.3); mv = v.mean(); ax.plot([mv, mv], [0, top * 1.1], color=INK, lw=1.2, ls=(0, (4, 3)), zorder=5); ax.text(mv + bw * .5, top * 1.13, f'平均 {mv:+.3f}%'.replace('-', '−'), color=INK, fontsize=12); return m, h, g
def note(v): n = np.sort(v); return f'{len(v)} 筆｜勝率 {(v > 0).mean() * 100:.0f}%｜中位 {np.median(v):+.3f}%｜標準差 {v.std():.2f}%｜最差 {n[0]:+.2f}%、最好 {n[-1]:+.2f}%'.replace('-', '−')
f, ax = plt.subplots(2, 1, figsize=(10, 9.6), dpi=150, facecolor='white')
for a, (k, _, nm, bw, lim) in zip(ax, S): E, pool = Z[k]; m, h, g = hist(a, E.net.to_numpy(), bw, lim, BLUE, [p for _, p in pool]); a.set_title(nm, loc='left', color=INK, fontsize=14, weight='bold', pad=26); a.text(0, 1.03, note(E.net.to_numpy()), transform=a.transAxes, color=MUT, fontsize=11.5); a.set_ylabel('占全部筆數 %', color=MUT)
ax[0].bar([0], [0], color=BLUE, label='盤整突破＋順勢'); ax[0].plot([], [], color=INK, lw=1.5, label='對照：一樣大、同方向，但不是這個結構'); ax[0].legend(frameon=False, loc='upper left', bbox_to_anchor=(0, .98), fontsize=11.5, labelcolor=INK); ax[1].set_xlabel('每筆淨報酬 %（抱 5 根、扣成本；兩端為超出範圍的合計，兩張圖橫軸刻度不同）', color=MUT); f.suptitle('盤整突破＋順勢：每筆報酬像一座以 0 為中心的山，只微微偏右', x=.02, ha='left', fontsize=16, weight='bold', color=INK); f.tight_layout(rect=(0, 0, 1, .985), h_pad=2.2); O = LAB / 'cache'; f.savefig(O / 'squeeze_1.png')
f, ax = plt.subplots(2, 2, figsize=(12, 8.6), dpi=150, facecolor='white')
for j, (k, _, nm, bw, lim) in enumerate(S):
    for i, (sd, col) in enumerate((('多', BLUE), ('空', ORG))):
        E = Z[k][0]; v = E.net[E.side == sd].to_numpy(); a = ax[i, j]; hist(a, v, bw * 2 if k == 'all' else bw * 2, lim, col); n = np.sort(v); a.set_title(f'{nm[:9] if j == 0 else "2011～2016"}　{sd}單', loc='left', color=INK, fontsize=13.5, weight='bold', pad=26); a.text(0, 1.03, f'{len(v)} 筆｜勝率 {(v > 0).mean() * 100:.0f}%｜合計 {v.sum():+.1f}%，其中最好 5 筆 {n[-5:].sum():+.1f}%'.replace('-', '−'), transform=a.transAxes, color=MUT, fontsize=11.5)
        if j == 0: a.set_ylabel('占該方向筆數 %', color=MUT)
        if i == 1: a.set_xlabel('每筆淨報酬 %', color=MUT)
f.suptitle('多空分開：兩段時期賺錢的方向剛好相反', x=.02, ha='left', fontsize=16, weight='bold', color=INK); f.tight_layout(rect=(0, 0, 1, .985), h_pad=2.2, w_pad=2.5); f.savefig(O / 'squeeze_2.png')
for k, _, nm, *_ in S:
    E, pool = Z[k]; w = lambda q: np.mean([q(p) for _, p in pool]); v = E.net; hi = .5 if k == 'all' else 1.; print(nm, f'淨 >+{hi}%：訊號 {(v > hi).mean() * 100:.0f}% 對照 {w(lambda p: (p > hi).mean()) * 100:.0f}%｜淨 <−{hi}%：訊號 {(v < -hi).mean() * 100:.0f}% 對照 {w(lambda p: (p < -hi).mean()) * 100:.0f}%｜勝率 {(v > 0).mean() * 100:.0f} vs {w(lambda p: (p > 0).mean()) * 100:.0f}｜對照平均 {w(np.mean):+.3f}'); D = data(k); dy = D['days']; [print('  ', t_, [(str(dy[D['bd'][int(r.t)]])[:10], r.side, round(float(r.net), 2)) for r in q.itertuples()]) for t_, q in (('最好5', E.nlargest(5, 'net')), ('最差5', E.nsmallest(5, 'net')))]
