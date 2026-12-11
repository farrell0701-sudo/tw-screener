# 觀察（觀察期，奇數代碼，進場日 2005-01～2024-08）：T1、T2、X1 的每筆進場，依「訊號日前 10 日內有沒有回測後創高、整理多久」分組
# 事件來源：pullback_types.py 的 250 日高點事件（含連續創高），只含奇數代碼、股池成交額 ≥ 20% 分位
import sys; from pathlib import Path
import numpy as np, pandas as pd
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = LAB / 'workbench/notes/out_consolidation'
B = Base(); d = pd.DatetimeIndex(B.dates); T = len(d); sid = np.asarray(B.sid).astype(str)
odd = pd.Series(sid).str[-1].map(lambda c: c.isdigit() and int(c) % 2 == 1).to_numpy()
EV = pd.read_pickle(LAB / 'cache/pullback_events_all.pkl')
ti = pd.Series(np.arange(T), index=d); EV['ti'] = ti.reindex(EV.date).to_numpy()
EV['jj'] = EV['j']   # wb 面板與 Base 欄位順序相同（已檢查）
EV = EV.dropna(subset=['ti', 'jj']).astype({'ti': int, 'jj': int})
evs = {j: g.sort_values('ti')[['ti', 'depth', 'total']].to_numpy() for j, g in EV.groupby('jj')}
K = 10
def cls(s, j):
    a = evs.get(j)
    if a is None: return 'e 近 10 日沒有創 250 日高'
    w = a[(a[:, 0] <= s) & (a[:, 0] > s - K)]
    if len(w) == 0: return 'e 近 10 日沒有創 250 日高'
    pb = w[w[:, 1] >= 0.03]
    if len(pb) == 0: return 'd 近 10 日只有連續創高'
    tot = pb[-1, 2]
    return 'a 回測後創高，整理 ≤5 日' if tot <= 5 else ('b 整理 6～20 日' if tot <= 20 else 'c 整理 > 20 日')
S2J = {}
from panel import load as _ld
for j, c in enumerate(sid): S2J.setdefault(c, []).append(j)
for j, c in enumerate(_ld(['C'])['meta']['security_key'].astype(str)): S2J.setdefault(c, []).insert(0, j)
VV = np.asarray(B.F['VALID'], bool)
LO, HI = pd.Timestamp('2005-01-01'), pd.Timestamp('2024-08-15')
rows = []
for nm, lab in (('v41', 'T1（V4.1）'), ('x1', 'T2（舊 X1）')):
    tr = pd.DataFrame([t for x in engine.make_sim(nm, B).run(20)['trades'] for t in x], columns=['code', 'd0', 'd1', 'w', 'ret', 'hold', 'why', 'st', 'lk'])
    tr['j'] = [next((j for j in S2J[c] if VV[ti[t0], j]), S2J[c][0]) for c, t0 in zip(tr.code, tr.d0)]
    tr = tr.groupby(['d0', 'j'], as_index=False).ret.mean()          # 同一筆交易在多條路徑重複出現 → 合併
    tr = tr[(tr.d0 >= LO) & (tr.d0 <= HI) & odd[tr.j]]
    for d0, j, r in tr[['d0', 'j', 'ret']].itertuples(index=False):
        s = ti[d0] - 1; rows.append((lab, d0, j, r, cls(s, j)))
# X1 主候選 x_dh5：每月名單、隔日開盤進、下次換股隔日開盤出（不含停損；同 M-459 口徑，扣成本 0.77%）
V = np.asarray(B.F['VALID'], bool); LU = np.asarray(B.get('LUL'), bool)
CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
xs = full.FullSim(engine.load_spec('x_dh5'), B); rd = [t for t in xs.rd if LO <= d[t] <= HI and t + 30 < T]
for i, a in enumerate(rd[:-1]):
    b = rd[i + 1]
    for j in xs.lists(a):
        if not odd[j] or LU[a + 1, j] or not np.isfinite(OA[a + 1, j]): continue
        r = np.clip(OAf[b + 1, j] / OA[a + 1, j] - 1, -0.9, 3) - 0.0077
        rows.append(('X1 主候選（x_dh5）', d[a + 1], j, r, cls(a, j)))
D = pd.DataFrame(rows, columns=['策略', 'd0', 'j', 'ret', '組'])
def summ(g):
    mon = g.groupby(g.d0.dt.to_period('M')).ret.mean(); t = mon.mean() / (mon.std() / np.sqrt(len(mon))) if len(mon) > 2 else np.nan
    return pd.Series({'筆數': len(g), '占比': np.nan, '平均': g.ret.mean(), '中位數': g.ret.median(), 't': t, '勝率': (g.ret > 0).mean(),
                      '左尾≤−10%': (g.ret <= -0.1).mean(), '右尾≥+15%': (g.ret >= 0.15).mean(),
                      '2005–15': g[g.d0 <= '2015-12-31'].ret.mean(), '2016–24': g[g.d0 >= '2016-01-01'].ret.mean()})
L = ['# T1、T2、X1 進場股依「訊號日前 10 日回測後創高、整理多久」分組（奇數代碼，進場 2005-01～2024-08；每筆報酬已扣成本）\n']
TB = {}
for s, g in D.groupby('策略', sort=False):
    tb = g.groupby('組').apply(summ); tb['占比'] = tb['筆數'] / tb['筆數'].sum()
    al = summ(g); al['占比'] = 1.0; tb.loc['全部'] = al; TB[s] = tb
    f = tb.copy()
    for c in f.columns:
        f[c] = f[c].map(lambda x: f'{int(x)}' if c == '筆數' else (f'{x:.1f}' if c == 't' else (f'{x:.0%}' if c in ('占比', '勝率') else (f'{x:.1%}' if '尾' in c else f'{x:+.2%}'))))
    L += [f'\n## {s}\n', f.to_markdown()]
txt = '\n'.join(L); print(txt); (OUT / '策略進場分組.md').write_text(txt, encoding='utf-8')
# 圖
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 9, 'axes.titlesize': 10})
grp = ['a 回測後創高，整理 ≤5 日', 'b 整理 6～20 日', 'c 整理 > 20 日', 'd 近 10 日只有連續創高', 'e 近 10 日沒有創 250 日高']
short = ['整理≤5日', '整理6–20日', '整理>20日', '只有連續創高', '近10日未創高']
fig, ax = plt.subplots(2, 3, figsize=(13, 6.4))
for k, (s, tb) in enumerate(TB.items()):
    tb = tb.reindex(grp); x = np.arange(len(grp)); allv = TB[s].loc['全部', '平均'] * 100
    a = ax[0, k]; a.bar(x, tb['平均'] * 100, 0.7, color=[ORANGE] + [BLUE] * 4)
    a.axhline(allv, color=GRAY, lw=1.2, ls='--')
    for xi, v, n, tt in zip(x, tb['平均'] * 100, tb['筆數'], tb['t']):
        if np.isfinite(v): a.text(xi, v + (0.1 if v >= 0 else -0.1), f'{v:+.2f}\nt{tt:.1f}\nn{int(n):,}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=7, color=INK)
    lo, hi = a.get_ylim(); a.set_ylim(min(lo, 0) * 1.3, hi * 1.45); a.axhline(0, color=INK2, lw=.8)
    a.set_title(f'{s}：每筆平均報酬（%）\n虛線＝全部 {allv:+.2f}%', fontsize=9.5); a.set_xticks(x, short, fontsize=7.5)
    b = ax[1, k]; b.plot(x, tb['左尾≤−10%'] * 100, '-o', color=ORANGE, lw=2, ms=5, label='左尾 ≤ −10%'); b.plot(x, tb['右尾≥+15%'] * 100, '-o', color=BLUE, lw=2, ms=5, label='右尾 ≥ +15%')
    for xi, u, v in zip(x, tb['左尾≤−10%'] * 100, tb['右尾≥+15%'] * 100):
        b.text(xi + 0.1, u + 0.5, f'{u:.0f}', fontsize=7, color=ORANGE); b.text(xi - 0.1, v + 0.5, f'{v:.0f}', fontsize=7, color=BLUE, ha='right')
    b.set_title('每筆尾部比例（%）'); b.set_xticks(x, short, fontsize=7.5); b.set_ylim(0, max(30, b.get_ylim()[1] * 1.1)); b.legend(frameon=False, fontsize=8)
    for z in (a, b): z.grid(axis='y', color='#eeeeee', lw=.8); z.set_axisbelow(True)
fig.suptitle('⑥ 三個策略的進場股：訊號日前 10 日「回測後創高、整理多久」（橘色＝整理 ≤5 日）', fontsize=11, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, '奇數代碼、進場 2005-01～2024-08。T1、T2 為引擎逐筆交易（20 路徑去重、含原出場規則）；X1 為每月名單持有到下次換股（無停損）。虛線＝該策略全部交易平均。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); fig.savefig(OUT / '圖6_策略進場分組.png', dpi=150); plt.close(fig)
