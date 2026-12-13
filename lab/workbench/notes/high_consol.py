# 觀察（觀察期，奇數代碼，每 5 日取樣 2005-01～2024-08）：高檔整理——過去 60 日曾在階梯或價差 ≥30%，現在退回整理（價差 0～20%＋V1–V2）
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
um = wb._mask(wb.universe(min_amt_q=0.2)); C = d.C; Cf = pd.DataFrame(C).ffill().to_numpy(); O1 = np.full((T, N), np.nan); O1[:-1] = d.O[1:]
ATRP = np.asarray(wb.f('atrp', n=20).a, np.float64)
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
sb = np.digitize(np.nan_to_num(SP, nan=-999), [-10, 0, 5, 10, 20, 30, 50]); vb = np.digitize(np.nan_to_num(ATRP * 100, nan=99), [1.80, 2.50, 3.24, 4.26])
ok = np.isfinite(SP) & np.isfinite(ATRP)
STAIR = ok & (((sb == 4) & (vb <= 1)) | ((sb == 5) & (vb == 1)) | ((sb == 6) & ((vb == 1) | (vb == 2))))
HOT = STAIR | (ok & (SP >= 30))
had = pd.DataFrame(HOT.astype(float)).rolling(60, min_periods=1).max().shift(1).fillna(0).to_numpy() > 0       # 過去 60 日（不含今天）曾經熱
peakSP = pd.DataFrame(np.where(ok, SP, np.nan)).rolling(60, min_periods=1).max().shift(1).to_numpy()
CONS = ok & (SP >= 0) & (SP < 10) & (vb <= 1)      # 修正：只看已退出階梯（價差 < 10%）者
dw = np.zeros((T, N), np.int32)
for t in range(1, T): dw[t] = np.where(CONS[t], dw[t - 1] + 1, 0)
f20, f60 = wb._fwd(20), wb._fwd(60)
hi60 = pd.DataFrame(Cf[::-1]).rolling(60, min_periods=1).max().to_numpy()[::-1]; MFE = np.full((T, N), np.nan); MFE[:-61] = hi60[1:-60] / O1[:-61] - 1
# 再噴：60 日內再回到價差 ≥30% 或進入階梯
reHot = np.zeros((T, N), bool); H_ = HOT.astype(np.int8); cs = np.cumsum(H_[::-1], axis=0)[::-1]
reHot[:-61] = (cs[1:-60] - cs[61:]) > 0
idx = np.array(wb._sample_idx('2005-01-01', '2024-08-31', 'D'))[::5]; idx = idx[idx < T - 62]
ii, jj = np.nonzero(um[idx] & (d.parity == 1)[None, :] & CONS[idx]); tt = idx[ii]
D = pd.DataFrame({'t': tt, 'j': jj, '高檔': had[tt, jj], 'dw': dw[tt, jj], 'sp': SP[tt, jj], 'peak': peakSP[tt, jj], 'r20': f20[tt, jj] - 0.0077, 'r60': f60[tt, jj] - 0.0077,
                  'mfe': MFE[tt, jj], '再噴': reHot[tt, jj]}).dropna(subset=['r60'])
D['date'] = d.dates[D.t]; D['退回'] = D.peak - D.sp
BOOM = 0.40; base_all = (MFE[idx][um[idx] & (d.parity == 1)[None, :]] >= BOOM); base = np.nanmean(base_all)
D['待'] = pd.cut(D.dw, [0, 5, 10, 20, 40, 9999], labels=['1–5 日', '6–10', '11–20', '21–40', '41+'])
agg = lambda g: pd.Series({'筆數': len(g), '20日淨': g.r20.mean(), '60日淨': g.r60.mean(), '60日中位': g.r60.median(), '60日淨勝率': (g.r60 > 0).mean(), '60日跌>20%': (g.r60 <= -0.2).mean(),
                           '最高漲幅中位': g.mfe.median(), '飆股提升倍數': (g.mfe >= BOOM).mean() / base, '60 日內再噴比例': g.再噴.mean(),
                           '2005–15 60日': g[g.date <= '2015-12-31'].r60.mean(), '2016–24 60日': g[g.date >= '2016-01-01'].r60.mean()})
L_ = [f'# 高檔整理（奇數、每 5 日取樣 2005-01～2024-08；整理＝價差 0～10%＋V1–V2（已退出階梯）；高檔＝過去 60 日曾在階梯或價差 ≥30%；飆股＝60 日內最高漲 ≥40%，全體比例 {base:.2%}；再噴＝60 日內再回階梯或價差 ≥30%）\n',
      '## 高檔整理 vs 一般整理\n' + D.groupby('高檔').apply(agg).rename(index={True: '高檔整理', False: '一般整理（之前沒漲過）'}).to_markdown(floatfmt='.3f'),
      '\n## 依已整理天數\n' + D.groupby(['高檔', '待'], observed=True).apply(agg).to_markdown(floatfmt='.3f')]
Hh = D[D.高檔].copy(); Hh['退回帶'] = pd.cut(Hh.退回, [0, 10, 20, 30, 999], labels=['退 0～10 點', '10～20', '20～30', '30+'])
Hh['現在價差'] = pd.cut(Hh.sp, [0, 5, 10, 20], labels=['0～5%', '5～10%', '10～20%'], right=False)
L_ += ['\n## 高檔整理：依退回幅度（過去 60 日最高價差 − 現在價差，百分點）\n' + Hh.groupby('退回帶', observed=True).apply(agg).to_markdown(floatfmt='.3f'),
       '\n## 高檔整理：依現在價差 × 已整理天數（60 日淨）\n' + Hh.pivot_table(index='現在價差', columns='待', values='r60', aggfunc='mean', observed=True).to_markdown(floatfmt='.3f'),
       '\n筆數\n' + Hh.pivot_table(index='現在價差', columns='待', values='r60', aggfunc='size', observed=True).to_markdown()]
txt = '\n'.join(L_); print(txt); open('out_tld6/結果_高檔整理.md', 'w').write(txt); D.to_pickle('/home/claude/tw-screener/lab/cache/high_consol.pkl')
BLUE, ORANGE, GRAY, INK, INK2, GREEN = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666', '#2a9d8f'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
R = D.groupby(['高檔', '待'], observed=True).apply(agg); labs = ['1–5 日', '6–10', '11–20', '21–40', '41+']
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for a, (c, ttl, mul) in zip(ax, [('60日淨', '60 日淨報酬（%）', 100), ('飆股提升倍數', '飆股提升倍數（1＝平均）', 1), ('60 日內再噴比例', '60 日內再噴比例（%）', 100)]):
    for hv, col, nm in ((True, BLUE, '高檔整理'), (False, GRAY, '一般整理')):
        g = R.loc[hv].reindex(labs); a.plot(range(5), g[c] * mul, '-o', color=col, lw=2, label=nm)
        for xi, v in enumerate(g[c] * mul): a.text(xi, v, f'{v:.1f}' if c != '60日淨' else f'{v:+.1f}', fontsize=7, color=col, ha='center', va='bottom')
    a.set_xticks(range(5), labs); a.set_title(ttl); a.grid(color='#f0f0f0', lw=.6); a.legend(frameon=False, fontsize=8); a.set_xlabel('已整理天數')
ax[1].axhline(1, color=INK2, ls='--', lw=.8)
fig.suptitle('高檔整理（過去 60 日曾漲上去）vs 一般整理：整理天數與之後表現｜整理＝價差 0～10%＋低波動 V1–V2（已退出階梯）｜奇數代碼、扣成本', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig('out_send/fig17_high_consol.png', dpi=140)
