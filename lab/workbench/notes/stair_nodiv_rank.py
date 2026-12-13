# 觀察（奇數）：①階梯內無背離為何最好 ②階梯內 20 日漲幅排序：前 25% vs 後 75%
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
SI = np.digitize(np.nan_to_num(SP), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP), [1.80, 2.50, 3.24, 4.26])
ST = np.isfinite(SP) & np.isfinite(AP) & (((SI == 4) & (AI <= 1)) | ((SI == 5) & (AI == 1)) | ((SI == 6) & ((AI == 1) | (AI == 2))))
stdays = pd.DataFrame(ST.astype(float)).rolling(60, min_periods=60).sum().to_numpy()
D, B, M = pd.read_pickle('/home/claude/tw-screener/lab/cache/div_more.pkl')
S = D[D.位置.isin(['階梯內', '階梯 20~30% V2'])].copy()
f = []
for t, j in zip(S.t, S.j):
    sp = SP[t - 59:t + 1, j]; k = int(np.nanargmax(sp)); tm = t - 59 + k; c = C[t - 59:t + 1, j]
    lc = np.log(c); x = np.arange(60); ok = np.isfinite(lc); r2 = np.corrcoef(x[ok], lc[ok])[0, 1] ** 2 if ok.sum() > 40 else np.nan
    dd = np.nanmin(c / np.fmax.accumulate(np.nan_to_num(c, nan=0)) - 1)
    f.append((SP[tm, j], AP[tm, j], ST[tm, j], r2, dd, stdays[t, j], AP[t, j] / AP[tm, j] if AP[tm, j] else np.nan))
S[['高點價差', '高點ATR', '高點在階梯', '60日直線度R2', '60日最大回撤', '近60日在階梯天數', 'ATR今÷高點時']] = f
S['組'] = np.where(S.背離 == '無 ≥0.95', '無背離', '有背離')
cols = ['sp', '高點價差', 'atr', '高點ATR', '高點在階梯', 'ATR今÷高點時', 'r20', '60日直線度R2', '60日最大回撤', '近60日在階梯天數', '大漲日']
out = ['# ① 階梯內創 60 日新高：無背離 vs 有背離（奇數 2005-01～2024-08）\n', '## 事件前特徵（中位數；高點在階梯＝比例）\n' +
       S.groupby('組')[cols].agg(lambda s: s.mean() if s.dtype == bool else s.median()).T.to_markdown(floatfmt='.3f')]
def agg(g): return pd.Series({'筆數': len(g), '60日超額': g.x60.mean(), '左尾≤−20%': (g.r60 <= -.2).mean(), '右尾≥+30%': (g.r60 >= .3).mean(), '先+10%比': g.先漲.mean(),
                              '2005–15': g[g.期 == '2005–15'].x60.mean(), '2016–24': g[g.期 == '2016–24'].x60.mean()})
out.append('\n## 結果\n' + S.groupby('組').apply(agg).to_markdown(floatfmt='.3f'))
S['速度'] = pd.qcut(S.r20, 3, labels=['慢', '中', '快']); out.append('\n## 控制 20 日漲幅（三分位）：60 日超額\n' + S.pivot_table(index='速度', columns='組', values='x60', aggfunc='mean', observed=True).to_markdown(floatfmt='.3f'))
S['來路'] = np.where(S.高點在階梯, '價差高點時已在階梯', '價差高點時在階梯外')
out.append('\n## 有背離者：價差高點時在不在階梯\n' + S[S.組 == '有背離'].groupby('來路').apply(agg).to_markdown(floatfmt='.3f'))
S['直線'] = pd.qcut(S['60日直線度R2'], 3, labels=['彎', '中', '直']); out.append('\n## 控制 60 日直線度：60 日超額\n' + S.pivot_table(index='直線', columns='組', values='x60', aggfunc='mean', observed=True).to_markdown(floatfmt='.3f'))
S['回撤'] = pd.cut(S['60日最大回撤'], [-1, -.15, -.08, 0], labels=['深 >15%', '中 8~15%', '淺 <8%']); out.append('\n## 控制近 60 日最大回撤：60 日超額（筆數）\n' + S.pivot_table(index='回撤', columns='組', values='x60', aggfunc=lambda s: f'{s.mean():.3f}（{len(s)}）', observed=True).to_markdown())
# ② 階梯內 20 日漲幅排序
M = M[M.位置 == '階梯'].copy(); rows = []
for t, g in M.groupby('t'):
    if len(g) < 8: continue
    g = g.copy(); g['pct'] = g.r20.rank(pct=True); rows.append(g)
R = pd.concat(rows); R['組'] = np.where(R.pct > .75, '前 25%（20 日漲最多）', '後 75%')
out.append(f'\n# ② 階梯內每月依 20 日漲幅排序（每月 ≥ 8 檔才算；{R.t.nunique()} 個月、平均每月 {R.groupby("t").size().mean():.1f} 檔）\n' + R.groupby('組').apply(agg).to_markdown(floatfmt='.3f'))
mo = R.groupby(['t', '組']).x60.mean().unstack(); diff = mo.iloc[:, 0] - mo.iloc[:, 1]
yr = d.dates[mo.index].year; rng = np.random.default_rng(1); ys = np.unique(yr); bs = []
for _ in range(2000):
    s = rng.choice(ys, len(ys)); bs.append(pd.concat([diff[yr == y] for y in s]).mean())
out.append(f'\n每月「前 25% − 後 75%」60 日超額差：平均 {diff.mean():+.2%}，前 25% 勝出月份 {(diff > 0).mean():.0%}，年區塊抽樣 95% 區間 {np.quantile(bs, .025):+.2%}～{np.quantile(bs, .975):+.2%}')
for p in ('2005–15', '2016–24'):
    dd_ = diff[(yr < 2016) if p == '2005–15' else (yr >= 2016)]; out.append(f'- {p}：差 {dd_.mean():+.2%}，勝出月份 {(dd_ > 0).mean():.0%}（{len(dd_)} 個月）')
R['十分位'] = np.ceil(R.pct * 10).clip(1, 10).astype(int)
dec = R.groupby('十分位').apply(agg); out.append('\n## 十分位（看是否 J 型或單調）\n' + dec.to_markdown(floatfmt='.3f'))
txt = '\n'.join(out); print(txt); open('out_div/結果_階梯無背離與排序.md', 'w').write(txt)
INK, INK2 = '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 10.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2})
fig, ax = plt.subplots(1, 3, figsize=(16, 5)); x = dec.index.to_numpy()
a = ax[0]; a.bar(x, dec['60日超額'] * 100, color=['#257de0' if i > 7.5 else '#9c9c9c' for i in x])
for xx, v in zip(x, dec['60日超額'] * 100): a.text(xx, v + .1, f'{v:+.1f}', ha='center', fontsize=8)
a.set_xticks(x); a.set_xlabel('階梯內 20 日漲幅十分位（1＝最少，10＝最多；藍＝前 25% 附近）'); a.set_title('60 日超額（%）'); a.axhline(0, color=INK2, lw=.7)
a = ax[1]; a.plot(x, dec['右尾≥+30%'] * 100, '-o', color='#257de0', label='右尾 ≥ +30%'); a.plot(x, dec['左尾≤−20%'] * 100, '-o', color='#f47230', label='左尾 ≤ −20%')
a.plot(x, dec['先+10%比'] * 100 / 5, '--', color=INK2, label='先碰 +10% 比（÷5）'); a.set_xticks(x); a.legend(frameon=False, fontsize=8); a.set_title('左右尾與延續率（%）')
a = ax[2]; cum = diff.cumsum() * 100; a.plot(d.dates[mo.index], cum, color='#257de0', lw=1.8); a.axhline(0, color=INK2, lw=.7)
a.set_title(f'每月「前 25% − 後 75%」60 日超額差的累計（勝出 {(diff > 0).mean():.0%} 個月）'); a.set_ylabel('累計點數（月重疊，只看方向）')
fig.suptitle('階梯內以 20 日漲幅排序：前 25% vs 後 75%｜奇數代碼、每月第一個交易日、2005-01～2024-08', fontsize=11.5, x=.01, ha='left', color=INK)
fig.text(.01, .005, '每月階梯內 ≥ 8 檔才算；60 日超額＝隔日開盤進、60 日後開盤出減同日全股池平均；累計線的各月 60 日窗口重疊，只看方向與穩定度。', fontsize=8, color=INK2)
fig.tight_layout(rect=(0, .03, 1, .93)); fig.savefig('out_div/fig_stair_rank.png', dpi=140)
