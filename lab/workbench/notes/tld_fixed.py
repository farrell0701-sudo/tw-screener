# 觀察（觀察期，奇數代碼，每月第一個交易日 2005-01～2024-08）：T_ld 百分位門檻（池內前 10%）vs 固定門檻
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
U = wb.universe(min_amt_q=0.2, parity='all'); um = wb._mask(U)          # 百分位要用全市場算（與 T2 相同）；統計只用奇數
TL = np.asarray(wb.f('tld').a, np.float64)
tr_ = d.taiex_tr; ma = pd.Series(tr_).rolling(200).mean().to_numpy(); bull = np.r_[False, (tr_ > ma)[:-1]]
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); f20, f60 = wb._fwd(20), wb._fwd(60)
KS = (4, 6, 8, 10); rows = []; ts = []
for t in idx:
    m = um[t] & np.isfinite(TL[t])
    if m.sum() < 100: continue
    q90 = np.nanquantile(TL[t, m], 0.9); b20 = np.nanmean(f20[t, m]); b60 = np.nanmean(f60[t, m])
    ts.append(dict(date=d.dates[t], q90=q90, **{f'n≥{k}': int((TL[t, m] >= k).sum()) for k in KS}, 全部=int(m.sum()), 多頭=bool(bull[t])))
    js = np.nonzero(m & (d.parity == 1))[0]
    for j in js:
        v = TL[t, j]; top = v >= q90
        rows.append((t, j, v, top, f20[t, j] - b20, f60[t, j] - b60, f60[t, j], bool(bull[t])))
D = pd.DataFrame(rows, columns=['t', 'j', 'tld', 'top10', 'x20', 'x60', 'r60', '多頭']).dropna(subset=['x20']); D['date'] = d.dates[D.t]
TS = pd.DataFrame(ts).set_index('date')
def agg(g):
    mon = g.groupby('t').x60.mean()
    return pd.Series({'筆數': len(g), '每月平均檔數(奇數)': g.groupby('t').size().reindex(TS.index.map(lambda x: d.dates.get_loc(x)), fill_value=0).mean(),
                      '20日超額': g.x20.mean(), '60日超額': g.x60.mean(), '60日t': mon.mean() / (mon.std() / np.sqrt(len(mon))), '60日跌>20%': (g.r60 <= -0.2).mean(), '60日漲>30%': (g.r60 >= 0.3).mean(),
                      '2005–15 60日': g[g.date <= '2015-12-31'].x60.mean(), '2016–24 60日': g[g.date >= '2016-01-01'].x60.mean()})
G = {'百分位：前 10%（現行）': D.top10}
for k in KS: G[f'固定：T_ld ≥ {k}'] = D.tld >= k
G['前 10% 但 < 6（只有百分位選到）'] = D.top10 & (D.tld < 6); G['≥ 6 但不在前 10%（只有固定選到）'] = ~D.top10 & (D.tld >= 6)
L_ = ['# T_ld 百分位 vs 固定門檻（奇數、股池、每月第一個交易日 2005-01～2024-08；百分位用全市場股池計算）\n',
      f"前 10% 門檻（T_ld 第 90 百分位）：中位 {TS.q90.median():.2f}、10%～90% 區間 {TS.q90.quantile(.1):.2f}～{TS.q90.quantile(.9):.2f}、最低 {TS.q90.min():.2f}（{TS.q90.idxmin():%Y-%m}）、最高 {TS.q90.max():.2f}（{TS.q90.idxmax():%Y-%m}）",
      f"大盤多頭時中位 {TS[TS.多頭].q90.median():.2f}、空頭時 {TS[~TS.多頭].q90.median():.2f}",
      '\n## 各定義\n' + pd.DataFrame({k: agg(D[v]) for k, v in G.items()}).T.to_markdown(floatfmt='.3f')]
for nm, b in (('大盤多頭', True), ('大盤空頭', False)):
    S = D[D.多頭 == b]; L_.append(f'\n## {nm}（{S.t.nunique()} 個月）\n' + pd.DataFrame({k: agg(S[v.loc[S.index]]) for k, v in G.items() if '只有' not in k}).T[['筆數', '20日超額', '60日超額', '60日t', '60日跌>20%']].to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt)
import os; os.makedirs('out_tld_fixed', exist_ok=True); open('out_tld_fixed/結果.md', 'w').write(txt); D.to_pickle('/home/claude/tw-screener/lab/cache/tld_fixed.pkl'); TS.to_pickle('/home/claude/tw-screener/lab/cache/tld_fixed_ts.pkl')
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(2, 2, figsize=(13, 7), gridspec_kw={'width_ratios': [1.6, 1]})
a = ax[0, 0]; a.plot(TS.index, TS.q90, color=BLUE, lw=1.6, label='前 10% 門檻（T_ld 第 90 百分位）')
for k, c in ((6, ORANGE), (8, GRAY)): a.axhline(k, color=c, ls='--', lw=1, label=f'固定門檻 {k}')
for s_, e_ in pd.Series(~TS.多頭).astype(int).diff().pipe(lambda x: zip(TS.index[x == 1], TS.index[x == -1])): a.axvspan(s_, e_, color='#eeeeee', zorder=0)
a.set_title('百分位門檻隨行情漂移（灰底＝大盤 200 日線下）'); a.legend(frameon=False, fontsize=7.5); a.grid(color='#f0f0f0', lw=.6)
a = ax[1, 0]
for k, c in ((4, '#9cc4f2'), (6, BLUE), (8, '#174f91')): a.plot(TS.index, TS[f'n≥{k}'] / TS.全部 * 100, color=c, lw=1.4, label=f'T_ld ≥ {k}')
a.axhline(10, color=ORANGE, ls='--', lw=1, label='百分位固定 10%'); a.set_title('固定門檻下，入池比例隨行情變動（%，全市場股池）'); a.legend(frameon=False, fontsize=7.5); a.grid(color='#f0f0f0', lw=.6)
A_ = pd.DataFrame({k: agg(D[v]) for k, v in G.items()}).T; x = np.arange(len(A_)); a = ax[0, 1]
a.barh(x, A_['60日超額'] * 100, color=[ORANGE] + [BLUE] * len(KS) + [GRAY, GRAY]); a.set_yticks(x, A_.index, fontsize=7.5); a.invert_yaxis(); a.axvline(0, color=INK2, lw=.8)
for xi, v, n in zip(x, A_['60日超額'] * 100, A_['每月平均檔數(奇數)']): a.text(v + .05, xi, f'{v:+.2f}（月均 {n:.0f} 檔）', va='center', fontsize=7.5, color=INK)
a.set_title('60 日超額（%，未扣成本）'); a.set_xlim(0, max(4, A_['60日超額'].max() * 140))
a = ax[1, 1]; a.barh(x, A_['60日跌>20%'] * 100, color=[ORANGE] + [BLUE] * len(KS) + [GRAY, GRAY]); a.set_yticks(x, A_.index, fontsize=7.5); a.invert_yaxis()
for xi, v in zip(x, A_['60日跌>20%'] * 100): a.text(v + .2, xi, f'{v:.1f}', va='center', fontsize=7.5, color=INK)
a.set_title('60 日跌 > 20% 比例（%）')
fig.suptitle('T_ld：百分位門檻（池內前 10%）vs 固定門檻｜奇數代碼、每月第一個交易日 2005-01～2024-08', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig('out_tld_fixed/圖_固定門檻.png', dpi=140)
