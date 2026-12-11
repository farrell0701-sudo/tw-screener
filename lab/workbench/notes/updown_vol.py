# 觀察（觀察期，奇數代碼，2005-01～2024-11 每月第一個交易日）：T_ld 前 25% vs 後 75%（皆 T_ld > 0）的向上／向下波動
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
U = wb.universe(min_amt_q=0.2); um = wb._mask(U)
C = d.C; R1 = np.full((T, N), np.nan); R1[1:] = C[1:] / C[:-1] - 1
TL = np.asarray(wb.f('tld').a, np.float64)
up2 = pd.DataFrame(np.where(R1 > 0, R1 ** 2, np.where(np.isfinite(R1), 0, np.nan))).rolling(20, min_periods=16).mean().to_numpy()
dn2 = pd.DataFrame(np.where(R1 < 0, R1 ** 2, np.where(np.isfinite(R1), 0, np.nan))).rolling(20, min_periods=16).mean().to_numpy()
UP, DN = np.sqrt(up2) * 100, np.sqrt(dn2) * 100
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M')
f20, f60 = wb._fwd(20), wb._fwd(60)
rows = []
for t in idx:
    m = um[t] & np.isfinite(TL[t]) & np.isfinite(UP[t]) & np.isfinite(DN[t])
    if m.sum() < 50: continue
    rk = pd.Series(TL[t, m]).rank(pct=True).to_numpy(); js = np.nonzero(m)[0]
    b20 = np.nanmean(f20[t, m]); b60 = np.nanmean(f60[t, m])
    keep = (d.parity[js] == 1) & (TL[t, js] > 0)
    for j, q in zip(js[keep], rk[keep]):
        rows.append((t, j, '前 25%' if q > 0.75 else '後 75%', UP[t, j], DN[t, j], f20[t, j] - b20, f60[t, j] - b60, f60[t, j], TL[t, j]))
D = pd.DataFrame(rows, columns=['t', 'j', '組', '向上', '向下', 'x20', 'x60', 'r60', 'tld']).dropna(subset=['x20'])
D['差值'] = D.向上 - D.向下; D['差比'] = D.差值 / (D.向上 + D.向下); D['date'] = d.dates[D.t]
# 60 日內 T_ld 轉負＝趨勢中斷
neg = np.zeros(len(D), bool)
for i, (t, j) in enumerate(zip(D.t, D.j)): neg[i] = np.nanmin(TL[t + 1:t + 61, j]) < 0 if t + 61 < T else np.nan
D['轉負60'] = neg.astype(float); D['左尾'] = (D.r60 <= -0.2).astype(float)
L_ = [f'# 向上／向下波動（20 日半標準差，日 %）：T_ld 前 25% vs 後 75%（皆 T_ld > 0），奇數、每月 1 次 2005-01～2024-08\n']
desc = D.groupby('組')[['向上', '向下', '差值', '差比']].describe(percentiles=[.1, .5, .9]).T
L_.append('## 分布\n' + desc.round(3).to_markdown())
L_.append(f"\n向上 > 向下 的比例：前 25% {(D[D.組 == '前 25%'].差值 > 0).mean():.0%}、後 75% {(D[D.組 == '後 75%'].差值 > 0).mean():.0%}")
def agg(g):
    mon = g.groupby('t').x20.mean(); tt = mon.mean() / (mon.std() / np.sqrt(len(mon)))
    return pd.Series({'筆數': len(g), '切點': np.nan, '20日超額': g.x20.mean(), 't20': tt, '60日超額': g.x60.mean(), '60日跌>20%': g.左尾.mean(), '60日內T_ld轉負': g.轉負60.mean(),
                      '2005–15 60日': g[g.date <= '2015-12-31'].x60.mean(), '2016–24 60日': g[g.date >= '2016-01-01'].x60.mean()})
TB = {}
for f in ('向上', '向下', '差值', '差比'):
    for grp, g in D.groupby('組'):
        q = g.groupby('t')[f].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1 if len(s) >= 10 else np.nan)
        tb = g.groupby(q).apply(agg); tb['切點'] = g.groupby(q)[f].median(); tb.index = [f'Q{int(i)}' for i in tb.index]; TB[(f, grp)] = tb
        L_.append(f'\n## {f}｜{grp}（每月組內五分位，Q1 最小）\n' + tb.to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt); open('out_updown/結果.md' if __import__('os').makedirs('out_updown', exist_ok=True) is None else '', 'w').write(txt)
D.to_pickle('/home/claude/tw-screener/lab/cache/updown_vol.pkl')
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
# 圖1：分布
fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
for a, (f, rng) in zip(ax, [('向上', (0, 6)), ('向下', (0, 6)), ('差值', (-3, 4)), ('差比', (-1, 1))]):
    for grp, col in (('前 25%', BLUE), ('後 75%', GRAY)):
        v = D.loc[D.組 == grp, f].clip(*rng); a.hist(v, bins=60, range=rng, density=True, histtype='step', lw=2, color=col, label=f'{grp}（中位 {D.loc[D.組 == grp, f].median():.2f}）')
    a.set_title({'向上': '向上波動（日 %）', '向下': '向下波動（日 %）', '差值': '差值＝向上 − 向下', '差比': '差比＝(上−下)÷(上+下)'}[f]); a.legend(frameon=False, fontsize=7.5)
    if f in ('差值', '差比'): a.axvline(0, color=INK2, lw=.8, ls='--')
    a.set_yticks([])
fig.suptitle('T_ld 前 25% vs 後 75%（皆 T_ld > 0）：過去 20 日向上／向下波動的分布', fontsize=11, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, '奇數代碼、2005-01～2024-08 每月第一個交易日；半標準差＝只取上漲（或下跌）日報酬平方的均方根。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.92)); fig.savefig('out_updown/圖1_分布.png', dpi=140); plt.close(fig)
# 圖2：五分位 → 60 日超額（線）、60 日跌>20%（條）
fig, ax = plt.subplots(2, 4, figsize=(14, 6.4))
for c_, f in enumerate(('向上', '向下', '差值', '差比')):
    for r_, grp in enumerate(('前 25%', '後 75%')):
        tb = TB[(f, grp)]; a = ax[r_, c_]; x = np.arange(5)
        a.bar(x, tb['60日跌>20%'] * 100, .6, color='#f9c7ad')
        for xi, v in zip(x, tb['60日跌>20%'] * 100): a.text(xi, v + .4, f'{v:.0f}', ha='center', fontsize=7, color=ORANGE)
        b = a.twinx(); b.plot(x, tb['60日超額'] * 100, '-o', color=BLUE, lw=2, ms=4)
        for xi, v in zip(x, tb['60日超額'] * 100): b.text(xi, v + .35, f'{v:+.1f}', ha='center', fontsize=7, color=BLUE)
        b.axhline(0, color=BLUE, lw=.6, alpha=.4); b.set_ylim(-5, 5); b.tick_params(colors=BLUE, labelsize=7); b.spines[['top']].set_visible(False)
        a.set_ylim(0, 30); a.set_xticks(x, [f'{v:.2f}' for v in tb.切點], fontsize=7.5); a.set_title(f'{grp}｜{f}', fontsize=9.5)
fig.suptitle('組內五分位（由小到大）：之後 60 日超額（藍線，右軸 %）與 60 日跌 > 20% 比例（橘條，%）', fontsize=11, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, '上排 T_ld 前 25%、下排後 75%（皆 T_ld > 0）。x 軸＝各組中位數。隔日開盤進場、超額＝減同日股池平均。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.93)); fig.savefig('out_updown/圖2_五分位.png', dpi=140); plt.close(fig)
