# 觀察（觀察期，奇數）：O-048 延伸——①無背離的劣勢是否來自快速上漲/大漲日 ②價差創高但股價未創高 ③背離×階梯 ④階梯內 20 日漲幅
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
r1 = np.full_like(C, np.nan); r1[1:] = C[1:] / C[:-1] - 1
big = pd.DataFrame((r1 >= .09).astype(float)).rolling(20, min_periods=20).sum().to_numpy()
r20 = np.full_like(C, np.nan); r20[20:] = C[20:] / C[:-20] - 1
hi60 = pd.DataFrame(C).rolling(60, min_periods=55).max().to_numpy(); spmax = pd.DataFrame(SP).rolling(60, min_periods=55).max().to_numpy()
f20, f60 = wb._fwd(20), wb._fwd(60); b20 = np.nanmean(np.where(um, f20, np.nan), 1); b60 = np.nanmean(np.where(um, f60, np.nan), 1)
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-08-31'), 'right')
SI = np.digitize(np.nan_to_num(SP), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP), [1.80, 2.50, 3.24, 4.26])
ST = np.isfinite(SP) & np.isfinite(AP) & (((SI == 4) & (AI <= 1)) | ((SI == 5) & (AI == 1)) | ((SI == 6) & ((AI == 1) | (AI == 2))))
def ft(t, j, H=60):
    e = O[t + 1, j]
    if not np.isfinite(e) or e <= 0: return np.nan
    for v in C[t + 1:t + 1 + H, j] / e - 1:
        if np.isfinite(v):
            if v >= .1: return 1.
            if v <= -.1: return 0.
    return np.nan
def enrich(D):
    t, j = D.t.to_numpy(), D.j.to_numpy()
    D['x20'] = f20[t, j] - b20[t]; D['x60'] = f60[t, j] - b60[t]; D['r60'] = f60[t, j] - .0077; D['先漲'] = [ft(a, b) for a, b in zip(t, j)]
    D['r20'] = r20[t, j]; D['大漲日'] = big[t, j]; D['sp'] = SP[t, j]; D['atr'] = AP[t, j]; D['階梯'] = ST[t, j]; D['date'] = d.dates[t]
    D['期'] = np.where(D.date < '2016-01-01', '2005–15', '2016–24'); return D
def agg(g): return pd.Series({'筆數': len(g), '20日超額': g.x20.mean(), '60日超額': g.x60.mean(), '60日淨勝率': (g.r60 > 0).mean(), '左尾≤−20%': (g.r60 <= -.2).mean(),
                              '右尾≥+30%': (g.r60 >= .3).mean(), '先+10%比': g.先漲.mean(), '2005–15': g[g.期 == '2005–15'].x60.mean(), '2016–24': g[g.期 == '2016–24'].x60.mean()})
out = ['# O-048 延伸（奇數 2005-01～2024-08）\n']
# ① 無背離 vs 背離：依 20 日漲幅、大漲日
D = pd.read_pickle('/home/claude/tw-screener/lab/cache/div_newhigh.pkl').dropna(subset=['背離']).copy(); D = enrich(D)
D['組'] = np.where(D.背離 == '無 ≥0.95', 'C 兩者皆創高（無背離）', np.where(D.背離.isin(['弱 0.8~0.95', '中 0.6~0.8']), 'A 股價創高、價差未創高（弱中背離）', 'A2 強背離 <0.6'))
qs = D.r20.quantile([.2, .4, .6, .8]).to_list(); D['速度'] = pd.cut(D.r20, [-9] + qs + [9], labels=[f'Q{i}' for i in range(1, 6)])
D['大漲日組'] = pd.cut(D.大漲日, [-1, 0, 1, 99], labels=['0 天', '1 天', '≥2 天'])
out.append(f'20 日漲幅五分位切點：' + '、'.join(f'{v:.1%}' for v in qs))
for col in ('速度', '大漲日組'):
    for m in ('60日超額', '左尾≤−20%', '筆數'):
        tb = D.groupby([col, '組'], observed=True).apply(agg)[m].unstack()
        out.append(f'\n## ① {col} × 組：{m}\n' + tb.to_markdown(floatfmt='.3f'))
# 無背離中「慢＋無大漲日」 vs 背離
slow = (D.速度.isin(['Q1', 'Q2', 'Q3'])) & (D.大漲日 == 0)
out.append('\n## ① 排除快速上漲與大漲日後（20 日漲幅 Q1～Q3 且 0 個大漲日）\n' + D[slow].groupby('組').apply(agg).to_markdown(floatfmt='.3f'))
out.append('\n## ① 價差 5～10%（低位階）內\n' + D[D.sp < 10].groupby('組').apply(agg).to_markdown(floatfmt='.3f'))
# ② 價差創 60 日新高、股價未創新高
cand = np.isfinite(spmax) & (SP >= spmax - 1e-9) & (SP >= 5) & (C < hi60 * 0.999) & um & np.isfinite(f60)
rows = []
for j in np.nonzero(d.parity == 1)[0]:
    last = -99
    for t in np.nonzero(cand[BEG:END, j])[0] + BEG:
        if t - last < 20: continue
        last = t; rows.append((t, j, C[t, j] / hi60[t, j] - 1))
B = enrich(pd.DataFrame(rows, columns=['t', 'j', '距60日高'])); B['組'] = 'B 價差創高、股價未創高'
ALL = pd.concat([D[['組', 'x20', 'x60', 'r60', '先漲', '期', 'sp', 'atr', 'r20']], B[['組', 'x20', 'x60', 'r60', '先漲', '期', 'sp', 'atr', 'r20']]])
t2 = ALL.groupby('組').apply(agg); t2['價差中位'] = ALL.groupby('組').sp.median(); t2['ATR中位'] = ALL.groupby('組').atr.median(); t2['20日漲幅中位'] = ALL.groupby('組').r20.median()
out.append('\n## ② 四組比較\n' + t2.to_markdown(floatfmt='.3f'))
out.append(f'\nB 組距 60 日高中位 {B.距60日高.median():.1%}（25%～75% {B.距60日高.quantile(.25):.1%}～{B.距60日高.quantile(.75):.1%}）')
B['距高'] = pd.cut(B.距60日高, [-1, -.05, -.02, 0], labels=['>5%', '2~5%', '<2%'])
out.append('\n## ② B 組依距 60 日高\n' + B.groupby('距高', observed=True).apply(agg).to_markdown(floatfmt='.3f'))
# ③ 背離 × 階梯
order = ['無 ≥0.95', '弱 0.8~0.95', '中 0.6~0.8', '強 <0.6']
D['位置'] = np.where(D.階梯, '階梯內', '階梯外')
D.loc[(D.sp >= 20) & (D.sp < 30) & (D.atr >= 1.8) & (D.atr < 2.5), '位置'] = '階梯 20~30% V2'
for m in ('60日超額', '左尾≤−20%', '先+10%比', '筆數'):
    out.append(f'\n## ③ 背離 × 位置：{m}\n' + D.groupby(['位置', '背離'], observed=True).apply(agg)[m].unstack()[order].to_markdown(floatfmt='.3f'))
out.append('\n## ③ 價差 20~30% 依波動：強背離左尾\n' + D[(D.sp >= 20) & (D.sp < 30)].assign(V=lambda x: pd.cut(x.atr, [0, 1.8, 2.5, 3.24, 4.26, 99], labels=['V1', 'V2', 'V3', 'V4', 'V5'])).pivot_table(index='V', columns='背離', values='r60', aggfunc=lambda s: f'{(s <= -.2).mean():.3f}（{len(s)}）', observed=True)[order].to_markdown())
# ④ 階梯內依 20 日漲幅（每月第一個交易日）
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); rows = []
for t in idx:
    js = np.nonzero((d.parity == 1) & um[t] & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(f60[t]) & np.isfinite(r20[t]))[0]
    rows += [(t, j) for j in js]
M = enrich(pd.DataFrame(rows, columns=['t', 'j'])); M['位置'] = np.where(M.階梯, '階梯', '其他')
for pos in ('階梯', '其他'):
    g = M[M.位置 == pos]; q = g.r20.quantile([.2, .4, .6, .8]).to_list()
    M.loc[g.index, '速度'] = pd.cut(g.r20, [-9] + q + [9], labels=['Q1 最慢', 'Q2', 'Q3', 'Q4', 'Q5 最快']).astype(str)
    out.append(f'\n## ④ {pos}：依 20 日漲幅五分位（切點 ' + '、'.join(f'{v:.1%}' for v in q) + '）\n' + M[M.位置 == pos].groupby('速度').apply(agg).to_markdown(floatfmt='.3f'))
M['大漲日組'] = pd.cut(M.大漲日, [-1, 0, 1, 99], labels=['0 天', '1 天', '≥2 天'])
out.append('\n## ④ 階梯內依過去 20 日大漲日（≥+9%）\n' + M[M.位置 == '階梯'].groupby('大漲日組', observed=True).apply(agg).to_markdown(floatfmt='.3f'))
txt = '\n'.join(out); print(txt); os.makedirs('out_div', exist_ok=True); open('out_div/結果_延伸.md', 'w').write(txt)
pd.to_pickle((D, B, M), '/home/claude/tw-screener/lab/cache/div_more.pkl')
