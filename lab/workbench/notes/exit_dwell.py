# 觀察（觀察期，奇數代碼）：①階梯進場後的出場空間；②在格子裡待的天數 vs 未來報酬、飆股起漲前的位置
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
um = wb._mask(wb.universe(min_amt_q=0.2)); C = d.C; Cf = pd.DataFrame(C).ffill().to_numpy(); Of = d.Ofill
O1 = np.full((T, N), np.nan); O1[:-1] = d.O[1:]
ATRP = np.asarray(wb.f('atrp', n=20).a, np.float64)
# ---------- ① 出場空間 ----------
E = pd.read_pickle('/home/claude/tw-screener/lab/cache/stair_migration.pkl')[['t', 'j', 'date']]
E = E[E.t + 252 < T].reset_index(drop=True)
def run_exit(t, j, kind, x=None, cap=250):
    px = O1[t, j]
    if not np.isfinite(px) or px <= 0: return np.nan, np.nan, np.nan
    if kind == 'fixed':
        k = t + 1 + x; return Of[k, j] / px - 1, x, np.nanmax(Cf[t + 1:k, j]) / px - 1
    s = x if kind == 'trail' else min(max(4 * ATRP[t, j], 0.04), 0.15)
    pk = -np.inf
    for k in range(t + 1, t + 1 + cap):
        c = C[k, j]
        if not np.isfinite(c): continue
        pk = max(pk, c)
        hit = c <= pk * (1 - s) or (kind == 'atr' and pk >= px * 1.06 and c < px * 1.005)
        if hit: return Of[k + 1, j] / px - 1, k + 1 - (t + 1), pk / px - 1
    k = t + 1 + cap; return Of[k, j] / px - 1, cap, pk / px - 1
RULES = [('固定 20 日', 'fixed', 20), ('固定 60 日', 'fixed', 60), ('固定 120 日', 'fixed', 120),
         ('高點回落 10%', 'trail', .10), ('高點回落 15%', 'trail', .15), ('高點回落 20%', 'trail', .20), ('ATR 移動停損（T2 式）', 'atr', None)]
rows = []
for nm, kind, x in RULES:
    out = np.array([run_exit(t, j, kind, x) for t, j in zip(E.t, E.j)])
    g = pd.DataFrame(out, columns=['gross', 'hold', 'mfe']); g['net'] = g.gross - 0.0077; g['date'] = E.date.to_numpy()
    cap_ = (g.gross / g.mfe).where(g.mfe > 0.05)
    rows.append(dict(出場=nm, 平均淨報酬=g.net.mean(), 中位淨=g.net.median(), 淨勝率=(g.net > 0).mean(), 平均持有日=g.hold.mean(),
                     每日淨效率bp=g.net.mean() / g.hold.mean() * 1e4, 跌超過10比例=(g.net <= -0.1).mean(), 賺超過30比例=(g.net >= 0.3).mean(),
                     持有期最高漲幅中位=g.mfe.median(), 撈回比例中位=cap_.median(), 撈回比例說明='實賺÷持有期最高漲幅（最高漲幅>5%者）',
                     **{'2005–15 淨': g[g.date <= '2015-12-31'].net.mean(), '2016–24 淨': g[g.date >= '2016-01-01'].net.mean()}))
X = pd.DataFrame(rows).set_index('出場').drop(columns=['撈回比例說明'])
L_ = [f'# ① 階梯進場（O-038 進入事件、隔日開盤進、{len(E)} 筆）後的出場比較（扣 0.77%；收盤觸發、隔日開盤出；回落與 ATR 最長 250 日）\n', X.to_markdown(floatfmt='.3f')]
# ---------- ② 待多久 ----------
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = ATRP * 100
okc = np.isfinite(SP) & np.isfinite(AP)
cell = np.where(okc, np.digitize(np.nan_to_num(SP), [-10, 0, 5, 10, 20, 30, 50]) * 5 + np.digitize(np.nan_to_num(AP), [1.80, 2.50, 3.24, 4.26]), -1)
dwell = np.zeros((T, N), np.int32)
for t in range(1, T):
    same = (cell[t] == cell[t - 1]) & (cell[t] >= 0); dwell[t] = np.where(same, dwell[t - 1] + 1, np.where(cell[t] >= 0, 1, 0))
f20, f60 = wb._fwd(20), wb._fwd(60)
hi60 = pd.DataFrame(Cf[::-1]).rolling(60, min_periods=1).max().to_numpy()[::-1]; MFE = np.full((T, N), np.nan); MFE[:-61] = hi60[1:-60] / O1[:-61] - 1
idx = np.array(wb._sample_idx('2005-01-01', '2024-08-31', 'D'))[::5]; idx = idx[idx < T - 61]
ii, jj = np.nonzero(um[idx] & (d.parity == 1)[None, :] & (cell[idx] >= 0)); tt = idx[ii]
D = pd.DataFrame({'t': tt, 'j': jj, 'cell': cell[tt, jj], 'dwell': dwell[tt, jj], 'r20': f20[tt, jj] - 0.0077, 'r60': f60[tt, jj] - 0.0077, 'mfe': MFE[tt, jj]}).dropna()
D['p'] = D.cell // 5; D['w'] = D.cell % 5; D['date'] = d.dates[D.t]
STAIR = {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}
def grp(p, w):
    if (p, w) in STAIR: return '階梯'
    if p in (1, 2, 3) and w <= 1: return '盤整區（價差 −10～10%＋V1–V2）'
    if w >= 3: return '高波動（V4–V5）'
    if p == 0: return '空頭（價差 < −10%）'
    return '其他'
D['區'] = [grp(p, w) for p, w in zip(D.p, D.w)]
D['待'] = pd.cut(D.dwell, [0, 5, 10, 20, 40, 80, 9999], labels=['1–5 日', '6–10', '11–20', '21–40', '41–80', '81+'])
BOOM = 0.40; base = (D.mfe >= BOOM).mean()
agg = lambda g: pd.Series({'筆數': len(g), '20日淨': g.r20.mean(), '60日淨': g.r60.mean(), '60日淨勝率': (g.r60 > 0).mean(), '60日跌>20%': (g.r60 <= -0.2).mean(),
                           '最高漲幅中位': g.mfe.median(), f'飆股比例（60 日內最高漲 ≥{BOOM:.0%}）': (g.mfe >= BOOM).mean(), '提升倍數': (g.mfe >= BOOM).mean() / base})
L_ += [f'\n# ② 在同一格連續待的天數 vs 之後報酬（ATR 版固定切點；奇數、每 5 日取樣 2005-01～2024-08；飆股基準比例 {base:.2%}）\n']
R2 = D.groupby(['區', '待'], observed=True).apply(agg)
L_.append(R2.to_markdown(floatfmt='.3f'))
# 飆股起漲前在哪：40 格提升倍數熱圖、以及「待 ≥21 日」時的提升倍數
lift = D.pivot_table(index='p', columns='w', values='mfe', aggfunc=lambda s: (s >= BOOM).mean() / base)
liftL = D[D.dwell >= 21].pivot_table(index='p', columns='w', values='mfe', aggfunc=lambda s: (s >= BOOM).mean() / base)
nL = D[D.dwell >= 21].pivot_table(index='p', columns='w', values='mfe', aggfunc='size')
L_ += ['\n## 飆股提升倍數（全部）\n' + lift.to_markdown(floatfmt='.2f'), '\n## 飆股提升倍數（已在該格待 ≥21 日）\n' + liftL.to_markdown(floatfmt='.2f'), '\n筆數（待 ≥21 日）\n' + nL.to_markdown()]
txt = '\n'.join(L_); print(txt); open('out_tld6/結果_出場與待多久.md', 'w').write(txt); D.to_pickle('/home/claude/tw-screener/lab/cache/exit_dwell_D.pkl'); X.to_pickle('/home/claude/tw-screener/lab/cache/exit_dwell_X.pkl')
# 圖
BLUE, ORANGE, GRAY, INK, INK2, GREEN = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666', '#2a9d8f'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4)); y = np.arange(len(X))
for a, (c, ttl, mul, fm) in zip(ax, [('平均淨報酬', '每筆平均淨報酬（%）', 100, '{:+.1f}'), ('每日淨效率bp', '每日淨效率（bp）', 1, '{:+.1f}'), ('撈回比例中位', '撈回比例中位（實賺 ÷ 持有期最高漲幅）', 100, '{:.0f}%')]):
    v = X[c] * mul; a.barh(y, v, color=[GRAY] * 3 + [BLUE] * 3 + [GREEN]); a.set_yticks(y, X.index); a.invert_yaxis(); a.set_title(ttl)
    for yi, vi, h in zip(y, v, X.平均持有日): a.text(vi, yi, ' ' + fm.format(vi) + (f'（{h:.0f} 日）' if c == '平均淨報酬' else ''), va='center', fontsize=7.5, color=INK)
    a.grid(axis='x', color='#eeeeee', lw=.6); a.set_axisbelow(True)
fig.suptitle(f'階梯進場後的出場比較｜{len(E)} 筆進入事件、奇數代碼、扣成本 0.77%', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig('out_send/fig13_exit.png', dpi=140)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6)); zs = ['階梯', '盤整區（價差 −10～10%＋V1–V2）', '高波動（V4–V5）', '其他', '空頭（價差 < −10%）']; cols = [BLUE, GREEN, ORANGE, GRAY, '#7a52c7']
labs = ['1–5 日', '6–10', '11–20', '21–40', '41–80', '81+']
for z, col in zip(zs, cols):
    g = R2.loc[z].reindex(labs); ax[0].plot(range(6), g['60日淨'] * 100, '-o', color=col, lw=2, label=z); ax[1].plot(range(6), g['提升倍數'], '-o', color=col, lw=2, label=z)
ax[0].set_title('在同一格已待天數 → 之後 60 日淨報酬（%）'); ax[1].set_title(f'在同一格已待天數 → 飆股提升倍數（60 日內最高漲 ≥{BOOM:.0%}；1＝平均）')
ax[1].axhline(1, color=INK2, ls='--', lw=.8)
for a in ax: a.set_xticks(range(6), labs); a.grid(color='#f0f0f0', lw=.6); a.legend(frameon=False, fontsize=7.5); a.set_xlabel('已在同一格連續待的天數')
fig.suptitle('整理品質：價差 × 波動 × 時間｜奇數代碼、每 5 日取樣 2005-01～2024-08、扣成本', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig('out_send/fig14_dwell.png', dpi=140)
