# 觀察（奇數）：橫盤後急拉創 60 日新高 → 之後是否回落、回落後是否再創高
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N; C, O = d.C, d.O
um = wb._mask(wb.universe(min_amt_q=0.2))
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
SI = np.digitize(np.nan_to_num(SP), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP), [1.80, 2.50, 3.24, 4.26])
ST = np.isfinite(SP) & np.isfinite(AP) & (((SI == 4) & (AI <= 1)) | ((SI == 5) & (AI == 1)) | ((SI == 6) & ((AI == 1) | (AI == 2))))
hi60 = pd.DataFrame(C).rolling(60, min_periods=55).max().to_numpy()
r30a = np.full_like(C, np.nan); r30a[30:] = C[30:] / C[:-30] - 1          # 近 30 日
r30b = np.full_like(C, np.nan); r30b[60:] = C[30:-30] / C[:-60] - 1       # 前 30 日（t-60→t-30）
H = [5, 10, 20, 40, 60]; F = {h: wb._fwd(h) for h in H}; Bm = {h: np.nanmean(np.where(um, F[h], np.nan), 1) for h in H}
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-08-31'), 'right')
cand = (C >= hi60 - 1e-9) & (r30a >= .15) & um & np.isfinite(F[60]) & np.isfinite(r30b)
rows = []
for j in np.nonzero(d.parity == 1)[0]:
    last = -99
    for t in np.nonzero(cand[BEG:END, j])[0] + BEG:
        if t - last < 20: continue
        b = r30b[t, j]
        if -.05 <= b <= .03: g = '橫盤後急拉'
        elif b > .05: g = '趨勢中加速'
        else: continue
        last = t
        e = O[t + 1, j]; c0 = C[t, j]; p = C[t + 1:t + 61, j]
        if not (np.isfinite(e) and e > 0): continue
        dd20 = np.nanmin(p[:20]) / c0 - 1; k = int(np.nanargmin(p[:20])) if np.isfinite(p[:20]).any() else 0
        fell = dd20 <= -.10
        # 回落後（低點之後）60 日窗口內是否再創新高（超過事件日收盤）
        after = p[k + 1:]; reh = np.isfinite(after).any() and np.nanmax(after) > c0
        kre = (k + 1 + int(np.argmax(after > c0))) if reh else -1
        rows.append(dict(t=t, j=j, 組=g, 階梯=ST[t, j], atr=AP[t, j], r30a=r30a[t, j], 前30=b, dd20=dd20, 回落10=fell, 再創高=reh, 再創高日=kre,
                         最高60=np.nanmax(p) / c0 - 1, **{f'x{h}': F[h][t, j] - Bm[h][t] for h in H}, r60=F[60][t, j] - .0077))
D = pd.DataFrame(rows); D['date'] = d.dates[D.t]; D['期'] = np.where(D.date < '2016-01-01', '2005–15', '2016–24')
def agg(g): return pd.Series({'筆數': len(g), **{f'{h}日超額': g[f'x{h}'].mean() for h in H}, '左尾≤−20%': (g.r60 <= -.2).mean(), '右尾≥+30%': (g.r60 >= .3).mean(),
                              '20日內回落≥10%': g.回落10.mean(), '60日內曾再創高': g.再創高.mean(), '60日內最高漲幅中位': g.最高60.median(),
                              '2005–15 60日': g[g.期 == '2005–15'].x60.mean(), '2016–24 60日': g[g.期 == '2016–24'].x60.mean()})
out = ['# 橫盤後急拉 vs 趨勢中加速（奇數 2005-01～2024-08；創 60 日新高且近 30 日 ≥ +15%；同檔 20 日一筆）\n', D.groupby('組').apply(agg).T.to_markdown(floatfmt='.3f')]
out.append('\n## 依位置（階梯內／外）\n' + D.groupby(['組', '階梯']).apply(agg)[['筆數', '20日超額', '60日超額', '左尾≤−20%', '20日內回落≥10%', '60日內曾再創高']].to_markdown(floatfmt='.3f'))
D['急拉幅'] = pd.cut(D.r30a, [.15, .25, .4, 9], labels=['15~25%', '25~40%', '40%+'])
out.append('\n## 依近 30 日急拉幅度\n' + D.groupby(['組', '急拉幅'], observed=True).apply(agg)[['筆數', '20日超額', '60日超額', '左尾≤−20%', '20日內回落≥10%', '60日內曾再創高']].to_markdown(floatfmt='.3f'))
# 回落者：回落後再創高的比例；若在「回落後再創高那天」才進場，之後表現
F2 = wb._fwd(20); F6 = F[60]; rr = []
for _, r in D[D.回落10].iterrows():
    if r.再創高日 < 0: continue
    t2 = int(r.t + 1 + r.再創高日)
    if t2 + 61 >= T: continue
    rr.append(dict(組=r.組, x20=F2[t2, r.j] - np.nanmean(np.where(um[t2], F2[t2], np.nan)), x60=F6[t2, r.j] - Bm[60][t2], r60=F6[t2, r.j] - .0077, 期=r.期))
RR = pd.DataFrame(rr)
out.append('\n## 回落 ≥10% 後再創高（超過事件日收盤）那天才進場：之後表現\n' + RR.groupby('組').agg(筆數=('x60', 'size'), 二十日超額=('x20', 'mean'), 六十日超額=('x60', 'mean'),
       左尾=('r60', lambda s: (s <= -.2).mean()), 右尾=('r60', lambda s: (s >= .3).mean()), 前期=('x60', lambda s: s[RR.loc[s.index, '期'] == '2005–15'].mean()), 後期=('x60', lambda s: s[RR.loc[s.index, '期'] == '2016–24'].mean())).to_markdown(floatfmt='.3f'))
out.append(f'\n回落者中再創高比例：' + '；'.join(f'{g} {v:.0%}' for g, v in D[D.回落10].groupby('組').再創高.mean().items()) + '；再創高所需天數中位：' + '；'.join(f'{g} {v:.0f} 日' for g, v in D[D.回落10 & D.再創高].groupby('組').再創高日.median().items()))
txt = '\n'.join(out); print(txt); os.makedirs('out_flat_spike', exist_ok=True); open('out_flat_spike/結果.md', 'w').write(txt); D.to_pickle('/home/claude/tw-screener/lab/cache/flat_spike.pkl')
INK, INK2 = '#222222', '#666666'; COL = {'橫盤後急拉': '#f47230', '趨勢中加速': '#257de0'}
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 10.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2})
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
a = ax[0]
for g, c in COL.items():
    s = D[D.組 == g]; a.plot([0] + H, [0] + [s[f'x{h}'].mean() * 100 for h in H], '-o', color=c, lw=2, label=f'{g}（{len(s)}）')
    for st, ls in ((True, ':'), (False, '--')):
        s2 = s[s.階梯 == st]
        if len(s2) >= 30: a.plot([0] + H, [0] + [s2[f'x{h}'].mean() * 100 for h in H], ls, color=c, lw=1, label=f'  {"階梯內" if st else "階梯外"}（{len(s2)}）')
a.axhline(0, color=INK2, lw=.7); a.set_xlabel('進場後交易日'); a.set_ylabel('累計超額（%）'); a.legend(frameon=False, fontsize=7.5); a.set_title('事件後的超額路徑（隔日開盤進場）')
a = ax[1]; t_ = D.groupby('組').apply(agg); x = np.arange(4); labs = ['20 日內回落 ≥10%', '回落者 60 日內再創高', '60 日左尾 ≤−20%', '60 日右尾 ≥+30%']
vals = {g: [t_.loc[g, '20日內回落≥10%'], D[(D.組 == g) & D.回落10].再創高.mean(), t_.loc[g, '左尾≤−20%'], t_.loc[g, '右尾≥+30%']] for g in COL}
for k, (g, c) in enumerate(COL.items()):
    a.bar(x + (k - .5) * .38, np.array(vals[g]) * 100, .36, color=c, label=g)
    for xx, v in zip(x + (k - .5) * .38, vals[g]): a.text(xx, v * 100 + 1, f'{v:.0%}', ha='center', fontsize=8)
a.set_xticks(x); a.set_xticklabels(labs, fontsize=8); a.set_ylabel('%'); a.legend(frameon=False, fontsize=8); a.set_title('會不會回落？回落後會不會再創高？')
a = ax[2]; tb = D.groupby(['組', '急拉幅'], observed=True).x60.mean().unstack(0) * 100
tb.plot.bar(ax=a, color=[COL[c] for c in tb.columns], rot=0, width=.75); a.axhline(0, color=INK2, lw=.7); a.set_xlabel('近 30 日急拉幅度'); a.set_ylabel('60 日超額（%）'); a.set_title('急拉越猛越差？'); a.legend(frameon=False, fontsize=8)
fig.suptitle('橫盤後急拉創 60 日新高：之後回落嗎？回落後再創高嗎？｜奇數代碼、2005-01～2024-08', fontsize=11.5, x=.01, ha='left', color=INK)
fig.text(.01, .005, '橫盤後急拉＝前 30 日（t−60→t−30）漲幅 −5%～+3% 且近 30 日 ≥ +15%；趨勢中加速＝前 30 日 > +5% 且近 30 日 ≥ +15%；回落＝20 日內收盤低於事件日收盤 10% 以上；再創高＝之後收盤高於事件日收盤。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, .03, 1, .93)); fig.savefig('out_flat_spike/fig_flat_spike.png', dpi=140)
