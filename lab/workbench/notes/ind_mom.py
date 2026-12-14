# 觀察（奇數）：個股動能拆成「產業動能」與「產業內相對動能」——近年動能增強來自哪一塊
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; um = wb._mask(wb.universe(min_amt_q=0.2)); dates = pd.DatetimeIndex(d.dates)
R120 = np.full_like(C, np.nan); R120[125:] = C[120:-5] / C[:-125] - 1
F21 = wb._fwd(21); ind = np.asarray(d.industry, dtype=object); odd = d.parity == 1
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); rows = []; share = []
for t in idx:
    U = np.nonzero(um[t] & np.isfinite(R120[t]) & pd.notna(ind))[0]
    s = pd.DataFrame({'r': R120[t, U], 'ind': ind[U]}, index=U)
    cnt = s.groupby('ind').r.transform('size'); s = s[cnt >= 5]
    s['ri'] = s.groupby('ind').r.transform('mean'); s['res'] = s.r - s.ri
    share.append((dates[t], s.ri.var() / s.r.var()))
    js = [j for j in s.index if odd[j] and np.isfinite(F21[t, j])]
    S = s.loc[js].copy(); S['f'] = F21[t, js]; S['f'] = S.f - S.f.mean()
    def sp(col):
        q = S[col].rank(pct=True); return S.f[q > .8].mean() - S.f[q <= .2].mean()
    # 產業層級：產業等權（奇數股）下月報酬，前 20% 產業 − 後 20% 產業
    I = S.groupby('ind').agg(ri=('ri', 'first'), f=('f', 'mean'), n=('f', 'size')); I = I[I.n >= 2]; qi = I.ri.rank(pct=True)
    rows.append((dates[t], sp('r'), sp('ri'), sp('res'), I.f[qi > .8].mean() - I.f[qi <= .2].mean(), len(I)))
M = pd.DataFrame(rows, columns=['date', '個股總動能', '產業動能（個股帶產業值）', '產業內相對動能', '產業層級（產業等權）', '產業數']).set_index('date')
Sh = pd.DataFrame(share, columns=['date', '產業解釋比例']).set_index('date')
cols = ['個股總動能', '產業動能（個股帶產業值）', '產業內相對動能', '產業層級（產業等權）']
P = {'2005–15': ('2005', '2015'), '2016–24': ('2016', '2024'), '2005–15 去掉 2008–09': None, '2013–24': ('2013', '2024'), '2005–12': ('2005', '2012')}
res = []
for p, rg in P.items():
    X = M.loc[(M.index.year < 2016) & ~M.index.year.isin([2008, 2009])] if rg is None else M.loc[rg[0]:rg[1]]
    res.append([p, len(X)] + [f'{X[c].mean():+.2%}（t {X[c].mean() / X[c].std() * np.sqrt(len(X)):.1f}）' for c in cols])
out = ['# 個股動能拆解：產業 vs 產業內（奇數、每月取樣、下 21 日報酬；產業＝現況分類、產業 ≥5 檔）\n', pd.DataFrame(res, columns=['期間', '月數'] + cols).to_markdown(index=False)]
out.append(f"\n產業平均報酬解釋個股 120 日報酬變異的比例（月平均）：2005–15 {Sh.loc[:'2015'].產業解釋比例.mean():.0%}、2016–24 {Sh.loc['2016':].產業解釋比例.mean():.0%}；每月有效產業數中位 {M.產業數.median():.0f}")
out.append(f"\n兩種動能月價差相關：產業 vs 產業內 {M[cols[1]].corr(M[cols[2]]):.2f}；個股總動能 vs 產業 {M[cols[0]].corr(M[cols[1]]):.2f}、vs 產業內 {M[cols[0]].corr(M[cols[2]]):.2f}")
# 迴歸：總動能 ~ 產業 + 產業內（分期）
for p, (a, b) in {'2005–15': ('2005', '2015'), '2016–24': ('2016', '2024')}.items():
    X = M.loc[a:b]; A = np.column_stack([np.ones(len(X)), X[cols[1]], X[cols[2]]]); bb, *_ = np.linalg.lstsq(A, X[cols[0]].to_numpy(), rcond=None)
    out.append(f'{p}：總動能 ≈ {bb[0]:+.4f} ＋ {bb[1]:.2f}×產業 ＋ {bb[2]:.2f}×產業內')
Y = M.groupby(M.index.year)[cols].mean(); out.append('\n## 逐年（月均）\n' + Y.to_markdown(floatfmt='+.3f'))
# 動能崩盤月：大盤前 24 月弱且當月反彈時
tx = pd.Series(d.taiex_tr, index=dates); mk = tx.reindex(M.index); M['大盤下月'] = (tx.shift(-21) / tx - 1).reindex(M.index)
w = M[M.大盤下月 > M.大盤下月.quantile(.9)]
out.append(f'\n## 大盤急漲月（下月大盤漲幅前 10%，{len(w)} 個月）\n' + w[cols].mean().to_frame('月均').T.to_markdown(floatfmt='+.2%'))
txt = '\n'.join(out); print(txt); os.makedirs('out_regime', exist_ok=True); open('out_regime/結果_產業動能.md', 'w').write(txt)
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
for c, col in zip(cols, ['#222222', '#c0392b', '#257de0', '#f2b134']):
    ax[0].plot(M.index, M[c].cumsum() * 100, color=col, lw=1.8 if c != cols[3] else 1.1, ls='-' if c != cols[3] else '--', label=c)
for x in ('2013-01-01', '2016-01-01'): ax[0].axvline(pd.Timestamp(x), color='#aaa', ls=':', lw=.8)
ax[0].axvspan(pd.Timestamp('2008-01-01'), pd.Timestamp('2009-12-31'), color='#eeeeee', zorder=0); ax[0].legend(frameon=False, fontsize=8.5); ax[0].set_ylabel('月價差累計（百分點）')
ax[0].set_title('個股動能＝產業動能＋產業內相對動能？（奇數代碼；灰底＝2008–09）', loc='left')
ax[1].plot(Sh.index, Sh.產業解釋比例 * 100, color='#c0392b', lw=1.2); ax[1].set_ylabel('產業解釋個股 120 日\n報酬變異（%）')
for x in ('2013-01-01', '2016-01-01'): ax[1].axvline(pd.Timestamp(x), color='#aaa', ls=':', lw=.8)
fig.tight_layout(); fig.savefig('out_regime/fig_ind_mom.png', dpi=140)
