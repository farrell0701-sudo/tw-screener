# 觀察（觀察期，奇數）：股價創 60 日新高但價差（EMA12−EMA200）低於近 60 日高點＝漲速放慢的背離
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
Cdf = pd.DataFrame(C); hi60 = Cdf.rolling(60, min_periods=55).max().to_numpy()
SPdf = pd.DataFrame(SP); spmax = SPdf.rolling(60, min_periods=55).max().to_numpy()
spargmax = SPdf.rolling(60, min_periods=55).apply(lambda x: 59 - np.nanargmax(x), raw=True).to_numpy()  # 距價差高點幾日
f20, f60 = wb._fwd(20), wb._fwd(60); b20 = np.nanmean(np.where(um, f20, np.nan), 1); b60 = np.nanmean(np.where(um, f60, np.nan), 1)
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-08-31'), 'right')
def ft(t, j, H=60):
    e = O[t + 1, j]
    if not np.isfinite(e) or e <= 0: return np.nan
    for v in C[t + 1:t + 1 + H, j] / e - 1:
        if np.isfinite(v):
            if v >= .1: return 1.
            if v <= -.1: return 0.
    return np.nan
cand = (C >= hi60 - 1e-9) & (SP >= 5) & um & np.isfinite(f60) & np.isfinite(spmax)
rows = []
for j in np.nonzero(d.parity == 1)[0]:
    last = -99
    for t in np.nonzero(cand[BEG:END, j])[0] + BEG:
        if t - last < 20: continue
        last = t; rows.append((t, j, SP[t, j], spmax[t, j], spargmax[t, j], AP[t, j]))
D = pd.DataFrame(rows, columns=['t', 'j', 'sp', 'spmax', 'agoMax', 'atr']); D['ratio'] = D.sp / D.spmax
D['x20'] = f20[D.t, D.j] - b20[D.t]; D['x60'] = f60[D.t, D.j] - b60[D.t]; D['r60'] = f60[D.t, D.j] - .0077
D['先漲'] = [ft(t, j) for t, j in zip(D.t, D.j)]; D['date'] = d.dates[D.t]; D['期'] = np.where(D.date < '2016-01-01', '2005–15', '2016–24')
D['背離'] = pd.cut(D.ratio, [-9, .6, .8, .95, 9], labels=['強 <0.6', '中 0.6~0.8', '弱 0.8~0.95', '無 ≥0.95'])
D.loc[(D.ratio < .95) & (D.agoMax < 10), '背離'] = np.nan  # 價差高點太近：不算背離也不算無
D['V'] = pd.cut(D.atr, [0, 1.8, 2.5, 3.24, 4.26, 99], labels=['V1', 'V2', 'V3', 'V4', 'V5'])
D['價差位階'] = pd.cut(D.sp, [5, 10, 20, 30, 50, 999], labels=['5~10', '10~20', '20~30', '30~50', '50+'])
def agg(g): return pd.Series({'筆數': len(g), '20日超額': g.x20.mean(), '60日超額': g.x60.mean(), '60日淨勝率': (g.r60 > 0).mean(), '左尾≤−20%': (g.r60 <= -.2).mean(),
                              '右尾≥+30%': (g.r60 >= .3).mean(), '先+10%比': g.先漲.mean(), '2005–15': g[g.期 == '2005–15'].x60.mean(), '2016–24': g[g.期 == '2016–24'].x60.mean(),
                              '價差中位': g.sp.median(), 'ATR中位': g.atr.median(), '價差高點在幾日前': g.agoMax.median()})
order = ['無 ≥0.95', '弱 0.8~0.95', '中 0.6~0.8', '強 <0.6']; X = D.dropna(subset=['背離'])
R = X.groupby('背離', observed=True).apply(agg).reindex(order)
yr = X.date.dt.year; yrs = np.unique(yr); rng = np.random.default_rng(1); ci = {}
for o in order[1:]:
    a_ = {y: X[(yr == y) & (X.背離 == o)].x60 for y in yrs}; b_ = {y: X[(yr == y) & (X.背離 == order[0])].x60 for y in yrs}; bs = []
    for _ in range(1000):
        s = rng.choice(yrs, len(yrs)); bs.append(pd.concat([a_[y] for y in s]).mean() - pd.concat([b_[y] for y in s]).mean())
    ci[o] = f'{np.mean(bs):+.2%}（{np.quantile(bs, .025):+.2%}～{np.quantile(bs, .975):+.2%}）'
R['60日超額−無背離（區塊抽樣 95%）'] = [ci.get(o, '') for o in order]
txt = f'# 股價創 60 日新高 × 價差背離（奇數 2005-01～2024-08；價差 ≥ 5%；同檔 20 日一筆；背離＝今日價差÷近 60 日最高價差，且價差高點在 ≥10 日前）\n\n' + R.to_markdown(floatfmt='.3f')
txt += f'\n\n（價差高點 < 10 日前、比值 < 0.95 而剔除：{D.背離.isna().sum()} 筆）'
txt += '\n\n## 同一 ATR 段內：60 日超額\n' + X.pivot_table(index='V', columns='背離', values='x60', aggfunc='mean', observed=True)[order].to_markdown(floatfmt='.3f')
txt += '\n\n## 同一 ATR 段內：筆數\n' + X.pivot_table(index='V', columns='背離', values='x60', aggfunc='size', observed=True)[order].to_markdown()
txt += '\n\n## 同一價差位階內：60 日超額\n' + X.pivot_table(index='價差位階', columns='背離', values='x60', aggfunc='mean', observed=True)[order].to_markdown(floatfmt='.3f')
txt += '\n\n## 同一價差位階內：左尾 ≤−20%\n' + X.pivot_table(index='價差位階', columns='背離', values='r60', aggfunc=lambda s: (s <= -.2).mean(), observed=True)[order].to_markdown(floatfmt='.3f')
txt += '\n\n## 同一價差位階內：筆數\n' + X.pivot_table(index='價差位階', columns='背離', values='x60', aggfunc='size', observed=True)[order].to_markdown()
print(txt); os.makedirs('out_div', exist_ok=True); open('out_div/結果.md', 'w').write(txt); D.to_pickle('/home/claude/tw-screener/lab/cache/div_newhigh.pkl')
INK, INK2 = '#222222', '#666666'; COL = ['#9c9c9c', '#f2b134', '#f47230', '#c0392b']
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.titlesize': 10.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2})
fig, ax = plt.subplots(1, 3, figsize=(16, 5.4)); x = np.arange(4)
a = ax[0]; a.bar(x, R['60日超額'] * 100, color=COL)
for xx, v, n in zip(x, R['60日超額'] * 100, R['筆數']): a.text(xx, v + .08 * np.sign(v or 1), f'{v:+.2f}%\n({int(n)})', ha='center', va='bottom' if v >= 0 else 'top', fontsize=8)
a.axhline(0, color=INK2, lw=.8); a.set_ylim(0, R['60日超額'].max() * 100 * 1.25); a.set_xticks(x); a.set_xticklabels(order); a.set_title('60 日超額（括號＝筆數）')
a = ax[1]; a.bar(x, R['先+10%比'] * 100, color=COL); a.axhline(50, color=INK2, ls='--', lw=.8); a.set_ylim(40, 75)
for xx, v in zip(x, R['先+10%比'] * 100): a.text(xx, v + .5, f'{v:.0f}%', ha='center', fontsize=8)
a.set_xticks(x); a.set_xticklabels(order); a.set_title('延續率：60 日內先碰 +10%（相對 −10%）')
a = ax[2]; w = .38
a.bar(x - w / 2, R['右尾≥+30%'] * 100, w, color='#257de0', label='右尾 ≥ +30%'); a.bar(x + w / 2, R['左尾≤−20%'] * 100, w, color='#f47230', label='左尾 ≤ −20%')
a.set_xticks(x); a.set_xticklabels(order); a.set_title('左右尾（%）'); a.legend(frameon=False, fontsize=8)
fig.suptitle('股價創 60 日新高、但價差（EMA12−EMA200）沒創新高＝漲速放慢的背離 → 之後延續嗎｜奇數代碼、2005-01～2024-08', fontsize=11.5, x=.01, ha='left', color=INK)
fig.text(.01, .005, '背離比值＝今日價差 ÷ 近 60 日最高價差（高點須在 10 日以前）；價差 ≥ 5% 的上升趨勢股；同一檔 20 日只取一筆；隔日開盤進場、漲停鎖死剔除。', fontsize=8, color=INK2)
fig.tight_layout(rect=(0, .03, 1, .93)); fig.savefig('out_div/fig_div.png', dpi=140)
