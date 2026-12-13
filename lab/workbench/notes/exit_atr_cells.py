# 觀察（觀察期，奇數代碼）：B 各格最適 ATR 倍數（每 20 日取樣、所有格子）；C 階梯進場：固定持有＋保護性停損
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
um = wb._mask(wb.universe(min_amt_q=0.2)); C = d.C; Of = d.Ofill; O1 = np.full((T, N), np.nan); O1[:-1] = d.O[1:]
ATRP = np.asarray(wb.f('atrp', n=20).a, np.float64)
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
sb = np.digitize(np.nan_to_num(SP, nan=-999), [-10, 0, 5, 10, 20, 30, 50]); vb = np.digitize(np.nan_to_num(ATRP * 100, nan=99), [1.80, 2.50, 3.24, 4.26])
H = 120; COST = 0.0077
def sim_batch(t, js, kind, x):
    """t 日訊號、t+1 開盤進；kind: 'atr'（x＝倍數）／'fix'（x＝(天數, 停損%)）；回傳 淨報酬、持有日"""
    px = O1[t, js]; Cw = C[t + 1:t + 1 + H, js]; Cw = pd.DataFrame(Cw).ffill().to_numpy()
    if kind == 'atr':
        s = np.clip(x * ATRP[t, js], 0.01, 0.5); pk = np.maximum.accumulate(np.where(np.isfinite(Cw), Cw, -np.inf), axis=0)
        hit = Cw <= pk * (1 - s)
        cap = H
    else:
        days, stp = x; cap = days; Cw = Cw[:days]
        hit = Cw <= px * (1 - stp) if stp else np.zeros_like(Cw, bool)
    first = np.where(hit.any(0), hit.argmax(0), cap - 1 if kind == 'atr' else cap)
    k = np.where(hit.any(0), t + 1 + first + 1, t + 1 + cap)               # 觸發隔日開盤出；未觸發：持有期滿隔日開盤
    ex = Of[np.minimum(k, T - 1), js]
    return ex / px - 1 - COST, k - (t + 1)
# ---------- B ----------
idx = np.array(wb._sample_idx('2005-01-01', '2024-04-30', 'D'))[::20]; idx = idx[idx + H + 2 < T]
KS = (2, 3, 4, 5, 6, 8); rows = []
for t in idx:
    js = np.nonzero(um[t] & (d.parity == 1) & np.isfinite(SP[t]) & np.isfinite(ATRP[t]) & np.isfinite(O1[t]) & (O1[t] > 0))[0]
    if len(js) == 0: continue
    base = dict(t=np.full(len(js), t), j=js, p=sb[t, js], w=vb[t, js])
    rec = pd.DataFrame(base)
    for k in KS:
        r, h = sim_batch(t, js, 'atr', k); rec[f'r{k}'] = r; rec[f'h{k}'] = h
    rows.append(rec)
B = pd.concat(rows, ignore_index=True); B['date'] = d.dates[B.t]
STAIR = {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}
eff = pd.DataFrame({k: B.groupby(['p', 'w']).apply(lambda g: g[f'r{k}'].mean() / g[f'h{k}'].mean() * 1e4) for k in KS})
win = pd.DataFrame({k: B.groupby(['p', 'w']).apply(lambda g: (g[f'r{k}'] > 0).mean()) for k in KS})
nn = B.groupby(['p', 'w']).size()
best = eff[nn >= 300].idxmax(axis=1)
L_ = [f'# B：各格 ATR 移動停損倍數（奇數、每 20 日取樣 2005-01～2024-04、{len(B)} 筆；停損＝k×ATR%（限 1%～50%）、無保本、最長 {H} 日、扣 0.77%）\n',
      '## 每日淨效率（bp），列＝(價差段, 波動段)\n' + eff[nn >= 300].round(1).assign(筆數=nn[nn >= 300], 最佳倍數=best).to_markdown()]
# 依波動段彙總（跨價差）、依價差段彙總
effW = pd.DataFrame({k: B.groupby('w').apply(lambda g: g[f'r{k}'].mean() / g[f'h{k}'].mean() * 1e4) for k in KS}); effW.index = [f'V{i + 1}' for i in effW.index]
effP = pd.DataFrame({k: B.groupby('p').apply(lambda g: g[f'r{k}'].mean() / g[f'h{k}'].mean() * 1e4) for k in KS})
retW = pd.DataFrame({k: B.groupby('w')[f'r{k}'].mean() for k in KS}); retW.index = effW.index
winW = pd.DataFrame({k: B.groupby('w')[f'r{k}'].apply(lambda s: (s > 0).mean()) for k in KS}); winW.index = effW.index
L_ += ['\n## 依波動段：每日淨效率（bp）\n' + effW.round(1).to_markdown(), '\n## 依波動段：平均淨報酬\n' + retW.round(3).to_markdown(), '\n## 依波動段：淨勝率\n' + winW.round(3).to_markdown(),
       '\n## 依價差段：每日淨效率（bp）\n' + effP.round(1).to_markdown()]
St = B[[(p, w) in STAIR for p, w in zip(B.p, B.w)]]
for nm, g in (('階梯', St), ('全部', B)):
    L_.append(f'\n## {nm}：各倍數（全期／2005–15／2016–24 每日淨效率 bp；平均淨；勝率；平均持有）\n' + pd.DataFrame({k: {'全期bp': g[f'r{k}'].mean() / g[f'h{k}'].mean() * 1e4,
        '2005–15bp': g[g.date <= '2015-12-31'][f'r{k}'].mean() / g[g.date <= '2015-12-31'][f'h{k}'].mean() * 1e4,
        '2016–24bp': g[g.date >= '2016-01-01'][f'r{k}'].mean() / g[g.date >= '2016-01-01'][f'h{k}'].mean() * 1e4,
        '平均淨': g[f'r{k}'].mean(), '勝率': (g[f'r{k}'] > 0).mean(), '持有日': g[f'h{k}'].mean()} for k in KS}).round(3).to_markdown())
# ---------- C ----------
E = pd.read_pickle('/home/claude/tw-screener/lab/cache/stair_migration.pkl')[['t', 'j', 'date']]; E = E[E.t + 125 < T]
VARS = [('固定 60 日', (60, None)), ('固定 60 日＋停損 10%', (60, .10)), ('固定 60 日＋停損 15%', (60, .15)), ('固定 60 日＋停損 20%', (60, .20)),
        ('固定 120 日', (120, None)), ('固定 120 日＋停損 10%', (120, .10)), ('固定 120 日＋停損 15%', (120, .15)), ('固定 120 日＋停損 20%', (120, .20))]
res = {}
for nm, x in VARS:
    rr, hh = [], []
    for t, g in E.groupby('t'):
        r, h = sim_batch(t, g.j.to_numpy(), 'fix', x); rr.append(pd.DataFrame({'r': r, 'h': h, 'date': d.dates[t]}))
    res[nm] = pd.concat(rr)
for k in (3, 4, 5):
    rr = []
    for t, g in E.groupby('t'):
        r, h = sim_batch(t, g.j.to_numpy(), 'atr', k); rr.append(pd.DataFrame({'r': r, 'h': h, 'date': d.dates[t]}))
    res[f'ATR {k} 倍移動停損'] = pd.concat(rr)
Cc = pd.DataFrame({nm: {'平均淨': g.r.mean(), '中位淨': g.r.median(), '淨勝率': (g.r > 0).mean(), '平均持有': g.h.mean(), '每日淨效率bp': g.r.mean() / g.h.mean() * 1e4,
                        '跌≤−10%': (g.r <= -.10).mean(), '跌≤−20%': (g.r <= -.20).mean(), '賺≥+20%': (g.r >= .20).mean(), '偏態': g.r.skew(),
                        '2005–15 淨': g[g.date <= '2015-12-31'].r.mean(), '2016–24 淨': g[g.date >= '2016-01-01'].r.mean()} for nm, g in res.items()}).T
L_.append(f'\n# C：階梯進場（O-038 進入事件 {len(E)} 筆）固定持有＋保護性停損（收盤跌破進場價 x%，隔日開盤出）\n' + Cc.to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt); open('out_tld6/結果_ATR倍數與保護停損.md', 'w').write(txt)
B.to_pickle('/home/claude/tw-screener/lab/cache/exit_atr_cells.pkl')
# 圖
BLUE, ORANGE, GRAY, INK, INK2, GREEN = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666', '#2a9d8f'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5)); cols = ['#174f91', BLUE, '#9cc4f2', ORANGE, '#b5451b']
for (vn, row), col in zip(effW.iterrows(), cols): ax[0].plot(KS, row.values, '-o', color=col, lw=2, label=vn)
ax[0].set_title('依波動段：ATR 倍數 → 每日淨效率（bp）'); ax[0].set_xlabel('ATR 倍數'); ax[0].legend(frameon=False, fontsize=8); ax[0].axhline(0, color=INK2, lw=.8)
for (vn, row), col in zip(winW.iterrows(), cols): ax[1].plot(KS, row.values * 100, '-o', color=col, lw=2, label=vn)
ax[1].set_title('依波動段：ATR 倍數 → 淨勝率（%）'); ax[1].set_xlabel('ATR 倍數'); ax[1].axhline(50, color=INK2, ls='--', lw=.8)
# 最佳倍數熱圖（每格，n ≥ 300）
M = np.full((8, 5), np.nan)
for (p, w), k in best.items(): M[p, w] = k
im = ax[2].imshow(M, origin='lower', cmap='Blues', vmin=1, vmax=9, aspect='auto')
for p in range(8):
    for w in range(5):
        if np.isfinite(M[p, w]): ax[2].text(w, p, f'{int(M[p, w])}\n{eff.loc[(p, w)].max():+.0f}bp', ha='center', va='center', fontsize=7.5, color='white' if M[p, w] >= 6 else INK)
for (p, w) in STAIR: ax[2].add_patch(plt.Rectangle((w - .5, p - .5), 1, 1, fill=False, ec='#e0393e', lw=1.6))
ax[2].set_xticks(range(5), [f'V{i + 1}' for i in range(5)]); ax[2].set_yticks(range(8), ['< −10%', '−10～0', '0～5', '5～10', '10～20', '20～30', '30～50', '50%+'], fontsize=7.5)
ax[2].set_title('各格每日淨效率最高的 ATR 倍數（紅框＝階梯）'); ax[2].spines[['top', 'right']].set_visible(True)
fig.suptitle('不同格子適合的 ATR 移動停損倍數｜奇數代碼、每 20 日取樣、最長 120 日、扣成本', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig('out_send/fig15_atr_cells.png', dpi=140)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.4)); bins = np.arange(-0.5, 1.01, 0.025)
for nm, col in (('固定 60 日', GRAY), ('固定 60 日＋停損 15%', BLUE), ('ATR 4 倍移動停損', ORANGE)):
    ax[0].hist(res[nm].r.clip(-.5, 1), bins=bins, histtype='step', lw=2, color=col, density=True, label=f'{nm}（勝率 {(res[nm].r > 0).mean():.0%}、中位 {res[nm].r.median():+.1%}）')
ax[0].axvline(0, color=INK2, lw=.8); ax[0].set_xlim(-.45, .8); ax[0].set_yticks([]); ax[0].legend(frameon=False, fontsize=7.5); ax[0].set_title('每筆淨報酬分布')
y = np.arange(len(Cc)); a = ax[1]; a.barh(y - .2, Cc['淨勝率'] * 100, .4, color=BLUE, label='淨勝率 %'); a.barh(y + .2, Cc['跌≤−10%'] * 100, .4, color=ORANGE, label='跌 ≤ −10% %')
for yi, v, b2, e_ in zip(y, Cc['淨勝率'] * 100, Cc['跌≤−10%'] * 100, Cc['每日淨效率bp']): a.text(v, yi - .2, f' {v:.0f}（{e_:.1f}bp）', va='center', fontsize=7, color=INK); a.text(b2, yi + .2, f' {b2:.0f}', va='center', fontsize=7, color=INK2)
a.set_yticks(y, Cc.index, fontsize=8); a.invert_yaxis(); a.legend(frameon=False, fontsize=7.5); a.set_title('勝率（括號＝每日淨效率）與左尾')
fig.suptitle(f'階梯進場：固定持有＋保護性停損｜{len(E)} 筆進入事件、奇數代碼、扣成本', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig('out_send/fig16_protect_stop.png', dpi=140)
