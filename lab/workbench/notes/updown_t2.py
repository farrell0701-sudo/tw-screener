# 觀察（觀察期，奇數代碼，進場 2005-01～2024-08）：T2（舊 X1）實際交易，訊號日的差比 vs 持有結果；另附 T_ld 本質的相關檢查
import sys, io, contextlib; from pathlib import Path
import numpy as np, pandas as pd
LAB = Path('/home/claude/tw-screener/lab')
sys.path[:0] = [str(LAB / 'workbench')] + [str(LAB / p) for p in ('kit', 'core', 'exp', 'data')]
import wb
from data import Base
import engine
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N; C = d.C
R1 = np.full((T, N), np.nan); R1[1:] = C[1:] / C[:-1] - 1
up = np.sqrt(pd.DataFrame(np.where(R1 > 0, R1 ** 2, np.where(np.isfinite(R1), 0, np.nan))).rolling(20, min_periods=16).mean().to_numpy())
dn = np.sqrt(pd.DataFrame(np.where(R1 < 0, R1 ** 2, np.where(np.isfinite(R1), 0, np.nan))).rolling(20, min_periods=16).mean().to_numpy())
DR = (up - dn) / (up + dn); r20 = np.asarray(wb.f('ret', n=20).a, np.float64)
B = Base(); ti = pd.Series(np.arange(T), index=d.dates)
from panel import load as _ld
S2J = {}
for j, c in enumerate(d.sid): S2J.setdefault(c, []).append(j)
for j, c in enumerate(_ld(['C'])['meta']['security_key'].astype(str)): S2J.setdefault(c, []).insert(0, j)
tr = pd.DataFrame([t for x in engine.make_sim('x1', B).run(20)['trades'] for t in x], columns=['code', 'd0', 'd1', 'w', 'ret', 'hold', 'why', 'st', 'lk'])
tr['j'] = [next((j for j in S2J[c] if d.valid[ti[t0], j]), S2J[c][0]) for c, t0 in zip(tr.code, tr.d0)]
tr = tr.groupby(['d0', 'j'], as_index=False).agg(ret=('ret', 'mean'), hold=('hold', 'mean'), why=('why', 'first'))
tr = tr[(tr.d0 >= '2005-01-01') & (tr.d0 <= '2024-08-15') & (d.parity[tr.j] == 1)].copy()
s = ti[tr.d0].to_numpy() - 1; tr['差比'] = DR[s, tr.j]; tr['r20'] = r20[s, tr.j]; tr = tr.dropna(subset=['差比'])
tr['左尾'] = (tr.ret <= -0.10).astype(float); tr['右尾'] = (tr.ret >= 0.20).astype(float)
def agg(g): return pd.Series({'筆數': len(g), '差比中位': g.差比.median(), '平均': g.ret.mean(), '中位': g.ret.median(), '勝率': (g.ret > 0).mean(),
                              '左尾≤−10%': g.左尾.mean(), '右尾≥+20%': g.右尾.mean(), '平均持有日': g.hold.mean(),
                              '2005–15': g[g.d0 <= '2015-12-31'].ret.mean(), '2016–24': g[g.d0 >= '2016-01-01'].ret.mean()})
tr['Q'] = pd.qcut(tr.差比.rank(method='first'), 5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])
L_ = [f'# T2（舊 X1）實際交易 × 訊號日差比（奇數，進場 2005-01～2024-08，{len(tr)} 筆，20 路徑去重；報酬含原出場規則、已扣成本）\n',
      '## 差比五分位\n' + tr.groupby('Q', observed=True).apply(agg).to_markdown(floatfmt='.3f'),
      f'\n差比 vs 訊號日 20 日報酬 Spearman {tr[["差比", "r20"]].corr("spearman").iloc[0, 1]:.2f}']
tr['r20T'] = pd.qcut(tr.r20.rank(method='first'), 3, labels=['20日漲少', '中', '20日漲多'])
rows = []
for k, g in tr.groupby('r20T', observed=True):
    q = pd.qcut(g.差比.rank(method='first'), 3, labels=['差比低', '中', '差比高']); t_ = g.groupby(q, observed=True).apply(agg); t_.index = [f'{k}｜{i}' for i in t_.index]; rows.append(t_)
L_.append('\n## 控制 20 日報酬（三分位內再分差比三分位）\n' + pd.concat(rows).to_markdown(floatfmt='.3f'))
L_.append('\n## 出場原因 × 差比五分位（占比）\n' + pd.crosstab(tr.Q, tr.why, normalize='index').round(2).to_markdown())
# T_ld 本質：與各種動能／風險調整動能的相關（奇數、股池、每月 1 次）
TL = np.asarray(wb.f('tld').a, np.float64); atr = np.asarray(wb.f('atrp', n=20).a, np.float64)
um = wb._mask(wb.universe(min_amt_q=0.2)); idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M')
cand = {f'{n} 日報酬': np.asarray(wb.f('ret', n=n).a, np.float64) for n in (20, 60, 120, 250)}
cand.update({f'{n} 日報酬 ÷ ATR%': cand[f'{n} 日報酬'] / atr for n in (60, 120, 250)}); cand['距 200 日線'] = np.asarray(wb.f('ma_dist', n=200).a, np.float64); cand['ATR%（波動）'] = atr
cor = {k: np.nanmean([pd.Series(TL[t, um[t]]).corr(pd.Series(v[t, um[t]]), method='spearman') for t in idx]) for k, v in cand.items()}
L_.append('\n## T_ld 與其他指標的截面 Spearman（每月平均）\n' + pd.Series(cor).round(2).to_frame('相關').to_markdown())
txt = '\n'.join(L_); print(txt); (LAB / 'workbench/notes/out_updown/結果_T2.md').write_text(txt, encoding='utf-8')
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
tb = tr.groupby('Q', observed=True).apply(agg); x = np.arange(5)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
ax[0].bar(x, tb.平均 * 100, .6, color=BLUE)
for xi, v in zip(x, tb.平均 * 100): ax[0].text(xi, v + .1, f'{v:+.2f}', ha='center', fontsize=8, color=INK)
ax[0].set_title('每筆平均報酬（%，扣成本）'); ax[0].axhline(0, color=INK2, lw=.8)
ax[1].plot(x, tb['左尾≤−10%'] * 100, '-o', color=ORANGE, lw=2, label='跌 ≤ −10%'); ax[1].plot(x, tb['右尾≥+20%'] * 100, '-o', color=BLUE, lw=2, label='漲 ≥ +20%')
ax[1].set_title('每筆尾部比例（%）'); ax[1].legend(frameon=False); ax[1].set_ylim(0, 30)
ax[2].bar(x, tb.平均持有日, .6, color=GRAY)
for xi, v in zip(x, tb.平均持有日): ax[2].text(xi, v + .3, f'{v:.1f}', ha='center', fontsize=8, color=INK)
ax[2].set_title('平均持有日（移動停損前撐多久）')
for a in ax: a.set_xticks(x, [f'{q}\n{v:+.2f}' for q, v in zip(tb.index, tb.差比中位)], fontsize=7.5); a.grid(axis='y', color='#eeeeee', lw=.6); a.set_axisbelow(True)
fig.suptitle(f'T2 實際交易：訊號日差比五分位（由低到高，x 軸下方為中位數）｜奇數代碼、進場 2005-01～2024-08、{len(tr)} 筆', fontsize=10.5, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(LAB / 'workbench/notes/out_updown/圖3_T2交易.png', dpi=140)
