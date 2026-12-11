# 觀察（觀察期，奇數代碼，事件 2005-01～2024-08）：T1（舊 V4.1）事件，強勢池由「T_ld 前 10%」改成固定門檻 T_ld ≥ k
# 做法：signals 規則 pool_q=0（不限強勢池，仍保留產業過濾與其他 T1 條件）取得全部事件，再依 T_ld 分組；現行事件＝預設規則的 RKV
import sys, io, contextlib; from pathlib import Path
import numpy as np, pandas as pd
LAB = Path('/home/claude/tw-screener/lab')
sys.path[:0] = [str(LAB / 'workbench')] + [str(LAB / p) for p in ('kit', 'core', 'exp', 'data')]
import wb
from data import Base, sig_for
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
B = Base(); s0 = sig_for(B, None); sA = sig_for(B, {'pool_q': 0.0})
cur = np.isfinite(np.asarray(s0['RKV'])); allv = np.isfinite(np.asarray(sA['RKV']))
TL = np.asarray(wb.f('tld').a, np.float64); um = wb._mask(wb.universe(min_amt_q=0.2, parity='all'))
tr_ = d.taiex_tr; ma = pd.Series(tr_).rolling(200).mean().to_numpy(); bull = np.r_[False, (tr_ > ma)[:-1]]
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-08-15'), 'right')
ii, jj = np.nonzero(allv[BEG:END] & (d.parity == 1)[None, :]); ii = ii + BEG
E = pd.DataFrame({'t': ii, 'j': jj, '現行': cur[ii, jj], 'tld': TL[ii, jj], '多頭': bull[ii]})
for h in (10, 20):
    r = wb._fwd(h); rnd = np.nanmean(np.where(um, r, np.nan), axis=1); E[f'r{h}'] = r[ii, jj] - 0.0077; E[f'x{h}'] = r[ii, jj] - rnd[ii]
E = E.dropna(subset=['x20']); E['date'] = d.dates[E.t]
def agg(g):
    mon = g.groupby(g.date.dt.to_period('M')).x20.mean()
    return pd.Series({'筆數': len(g), '每月事件': g.groupby(g.date.dt.to_period('M')).size().sum() / 236, '10日超額': g.x10.mean(), '20日超額': g.x20.mean(), '20日t': mon.mean() / (mon.std() / np.sqrt(len(mon))),
                      '20日淨勝率': (g.r20 > 0).mean(), '20日跌≤−10%': (g.r20 <= -0.1).mean(), '20日漲≥+15%': (g.r20 >= 0.15).mean(),
                      '空頭事件占比': (~g.多頭).mean(), '2005–15': g[g.date <= '2015-12-31'].x20.mean(), '2016–24': g[g.date >= '2016-01-01'].x20.mean()})
G = {'現行 T1（T_ld 前 10%）': E.現行, '全部事件（不限強勢池）': E.現行 | ~E.現行}
for k in (3, 4, 6, 8): G[f'T_ld ≥ {k}'] = E.tld >= k
G['現行但 T_ld < 6'] = E.現行 & (E.tld < 6); G['T_ld ≥ 6 但不在現行'] = ~E.現行 & (E.tld >= 6)
A = pd.DataFrame({k: agg(E[v]) for k, v in G.items()}).T
L_ = ['# T1 事件：強勢池百分位 vs 固定門檻（奇數、事件 2005-01～2024-08；隔日開盤進、10／20 日開盤出；超額未扣成本，勝率與尾部扣 0.77%）\n', A.to_markdown(floatfmt='.3f')]
for nm, b in (('大盤多頭（200 日線上）', True), ('大盤空頭', False)):
    S = E[E.多頭 == b]; L_.append(f'\n## {nm}\n' + pd.DataFrame({k: agg(S[v.loc[S.index]]) for k, v in G.items() if '但' not in k}).T[['筆數', '20日超額', '20日t', '20日跌≤−10%']].to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt); Path('out_tld_fixed/結果_T1.md').write_text(txt, encoding='utf-8')
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4)); x = np.arange(len(A)); col = [ORANGE, GRAY] + [BLUE] * 4 + ['#c9c9c9', '#c9c9c9']
for a, (c, ttl, mul, fm) in zip(ax, [('20日超額', '20 日超額（%，未扣成本）', 100, '{:+.2f}'), ('20日跌≤−10%', '20 日跌 ≤ −10%（%）', 100, '{:.1f}'), ('每月事件', '每月事件數（奇數）', 1, '{:.0f}')]):
    v = A[c] * mul; a.barh(x, v, color=col); a.set_yticks(x, A.index, fontsize=7.5); a.invert_yaxis(); a.set_title(ttl)
    for xi, vi in zip(x, v): a.text(vi, xi, ' ' + fm.format(vi), va='center', fontsize=7.5, color=INK)
    a.axvline(0, color=INK2, lw=.8); a.grid(axis='x', color='#eeeeee', lw=.6); a.set_axisbelow(True)
fig.suptitle('T1 事件：強勢池用百分位（前 10%）vs 固定門檻（T_ld ≥ k）｜奇數代碼、2005-01～2024-08', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig('out_tld_fixed/圖3_T1固定門檻.png', dpi=140)
