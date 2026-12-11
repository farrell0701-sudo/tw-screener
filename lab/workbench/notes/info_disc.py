# 觀察（觀察期，奇數代碼，每月第一個交易日 2005-01～2024-08）：資訊離散度 ID（Da, Gurun, Warachka 2014）與價差％×波動％ 階梯
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
um = wb._mask(wb.universe(min_amt_q=0.2)); C = d.C
R1 = np.full((T, N), np.nan); R1[1:] = C[1:] / C[:-1] - 1
pos = pd.DataFrame(np.where(np.isfinite(R1), (R1 > 0).astype(float), np.nan)); neg = pd.DataFrame(np.where(np.isfinite(R1), (R1 < 0).astype(float), np.nan))
def ID(n, skip=0):
    p = pos.shift(skip).rolling(n, min_periods=int(n * .8)).mean().to_numpy(); q = neg.shift(skip).rolling(n, min_periods=int(n * .8)).mean().to_numpy()
    pr = np.full((T, N), np.nan); pr[n + skip:] = C[n + skip - skip:T - skip][: T - n - skip] if False else np.nan
    Cs = pd.DataFrame(C).ffill(); ret = (Cs.shift(skip) / Cs.shift(skip + n) - 1).to_numpy()
    return np.sign(ret) * (q - p), ret
ID120, P120 = ID(120); ID230, P230 = ID(230, 20)
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
sb = lambda s: np.digitize(s, [10, 20, 30, 50]); vb = lambda a: np.digitize(a, [1.80, 2.50, 3.24, 4.26])
f60 = wb._fwd(60); b60 = np.nanmean(np.where(um, f60, np.nan), axis=1)
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); rows = []
for t in idx:
    js = np.nonzero(um[t] & (d.parity == 1) & np.isfinite(ID120[t]) & np.isfinite(ID230[t]) & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(f60[t]))[0]
    s_, v_ = sb(SP[t, js]), vb(AP[t, js]); st = ((s_ == 1) & (v_ <= 1)) | ((s_ == 2) & (v_ == 1)) | ((s_ == 3) & ((v_ == 1) | (v_ == 2)))
    for k, j in enumerate(js): rows.append((t, j, ID120[t, j], ID230[t, j], P120[t, j], P230[t, j], SP[t, j], AP[t, j], st[k], f60[t, j] - b60[t], f60[t, j] - 0.0077))
D = pd.DataFrame(rows, columns=['t', 'j', 'ID120', 'ID230', 'P120', 'P230', 'sp', 'atr', '階梯', 'x60', 'r60']); D['date'] = d.dates[D.t]
agg = lambda g: pd.Series({'筆數': len(g), '60日超額': g.x60.mean(), '60日淨勝率': (g.r60 > 0).mean(), '跌>20%': (g.r60 <= -0.2).mean(), '漲>30%': (g.r60 >= 0.3).mean(),
                           '2005–15': g[g.date <= '2015-12-31'].x60.mean(), '2016–24': g[g.date >= '2016-01-01'].x60.mean()})
L_ = ['# 資訊離散度 ID（奇數、每月第一個交易日 2005-01～2024-08；ID 低＝連續、高＝跳躍）\n']
for nm, idc, pc in (('120 日', 'ID120', 'P120'), ('250 日扣最近 20 日（論文版）', 'ID230', 'P230')):
    W = D[D.groupby('t')[pc].rank(pct=True) >= 0.7].copy()
    W['ID五分位'] = W.groupby('t')[idc].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=['Q1 連續', 'Q2', 'Q3', 'Q4', 'Q5 跳躍']) if len(s) >= 10 else np.nan)
    L_.append(f'\n## 贏家（{nm}報酬前 30%）內 ID 五分位\n' + W.groupby('ID五分位', observed=True).apply(agg).to_markdown(floatfmt='.3f'))
# 階梯 vs ID
L_.append('\n## ID 與價差％、ATR％ 的截面相關（每月平均 Spearman）\n' + '、'.join(f"{a}–{b} {D.groupby('t').apply(lambda g, a=a, b=b: g[a].corr(g[b], method='spearman')).mean():.2f}" for a, b in (('ID120', 'atr'), ('ID120', 'sp'), ('ID230', 'atr'), ('ID120', 'ID230'))))
L_.append('\n## 階梯 vs 非階梯（價差 10～50%）的 ID 中位數\n' + D[D.sp.between(10, 50)].groupby('階梯')[['ID120', 'ID230']].median().to_markdown(floatfmt='.3f'))
# 控制 ID：價差 10～50% 股票內，ID120 三分位 × 是否階梯
S = D[D.sp.between(10, 50)].copy(); S['ID三分位'] = pd.qcut(S.ID120.rank(method='first'), 3, labels=['連續', '中', '跳躍'])
pv = S.groupby(['ID三分位', '階梯'], observed=True).apply(agg)
L_.append('\n## 價差 10～50% 股票：ID120 三分位 × 是否在階梯\n' + pv.to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt); open('out_tld6/結果_資訊離散度.md', 'w').write(txt); D.to_pickle('/home/claude/tw-screener/lab/cache/info_disc.pkl')
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
W = D[D.groupby('t').P120.rank(pct=True) >= 0.7].copy(); W['q'] = W.groupby('t').ID120.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False))
A_ = W.groupby('q').apply(agg); x = np.arange(5); a = ax[0]; a.bar(x, A_['60日超額'] * 100, .6, color=BLUE)
for xi, v in zip(x, A_['60日超額'] * 100): a.text(xi, v + .05, f'{v:+.2f}', ha='center', fontsize=8, color=INK)
b = a.twinx(); b.plot(x, A_['跌>20%'] * 100, '-o', color=ORANGE, lw=2); b.set_ylim(0, 20); b.tick_params(colors=ORANGE); b.spines[['top']].set_visible(False)
a.set_xticks(x, ['Q1 連續', 'Q2', 'Q3', 'Q4', 'Q5 跳躍']); a.set_title('120 日贏家（前 30%）內 ID 五分位：60 日超額（藍，%）／跌 > 20%（橘，右軸 %）')
a = ax[1]; P2 = pv['60日超額'].unstack() * 100; xx = np.arange(3)
a.bar(xx - .2, P2[False], .38, color=GRAY, label='不在階梯'); a.bar(xx + .2, P2[True], .38, color=BLUE, label='在階梯')
for xi, v in zip(xx - .2, P2[False]): a.text(xi, v + .05, f'{v:+.2f}', ha='center', fontsize=8, color=INK)
for xi, v in zip(xx + .2, P2[True]): a.text(xi, v + .05, f'{v:+.2f}', ha='center', fontsize=8, color=INK)
a.set_xticks(xx, P2.index); a.set_title('價差 10～50% 股票：ID 三分位 × 是否在階梯（60 日超額 %）'); a.legend(frameon=False)
for z in ax: z.grid(axis='y', color='#f0f0f0', lw=.6); z.set_axisbelow(True)
fig.suptitle('資訊離散度（溫水煮青蛙假說）在台股：連續型漲勢是否較好？能否解釋階梯？｜奇數代碼、每月 2005-01～2024-08', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig('out_tld6/圖8_資訊離散度.png', dpi=140)
