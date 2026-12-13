# 觀察（奇數）：營收是否改變高波動格的意義——各座標區域內依營收創高 R4 分組
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; um = wb._mask(wb.universe(min_amt_q=0.2))
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
R4 = np.asarray(wb.f('rev_high', m=3, lookback=24).a, np.float64); YOY = np.asarray(wb.f('rev_yoy', m=3).a, np.float64)
SI = np.digitize(np.nan_to_num(SP), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP), [1.80, 2.50, 3.24, 4.26])
f60 = wb._fwd(60); b60 = np.nanmean(np.where(um, f60, np.nan), 1)
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); rows = []
for t in idx:
    js = np.nonzero(um[t] & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(f60[t]))[0]
    rk = pd.Series(R4[t, js]).rank(pct=True).to_numpy(); yk = pd.Series(YOY[t, js]).rank(pct=True).to_numpy()
    for n, j in enumerate(js): rows.append((t, j, SI[t, j], AI[t, j], rk[n], yk[n], f60[t, j] - b60[t], f60[t, j] - .0077))
D = pd.DataFrame(rows, columns=['t', 'j', 'si', 'ai', 'r4', 'yoy', 'x60', 'r60']); D['date'] = d.dates[D.t]; D['期'] = np.where(D.date < '2016-01-01', '2005–15', '2016–24')
STAIR = {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}
def region(si, ai):
    if (si, ai) in STAIR: return '① 階梯'
    if si >= 5 and ai >= 3: return '② 高價差（20%+）× 高波動（V4–V5）'
    if si <= 4 and si >= 3 and ai >= 3: return '③ 中價差（5～20%）× 高波動'
    if si >= 3 and ai <= 2: return '④ 價差 5%+ × 低中波動（階梯外）'
    return '⑤ 價差 < 5%（未成趨勢）'
D['區域'] = [region(a, b) for a, b in zip(D.si, D.ai)]
D['營收'] = pd.cut(D.r4, [0, .4, .8, .9, 1.0001], labels=['後 40%', '中 40%', '前 10～20%', '前 10%']).astype(str).replace('nan', '無資料')
def agg(g): return pd.Series({'筆數': len(g), '60日超額': g.x60.mean(), '左尾≤−20%': (g.r60 <= -.2).mean(), '右尾≥+30%': (g.r60 >= .3).mean(),
                              '2005–15': g[g.期 == '2005–15'].x60.mean(), '2016–24': g[g.期 == '2016–24'].x60.mean()})
RG = sorted(D.區域.unique()); GG = ['後 40%', '中 40%', '前 10～20%', '前 10%']
out = ['# 營收創高（R4，股池內百分位）× 座標區域（奇數、每月第一個交易日 2005-01～2024-08）\n']
for m in ('60日超額', '左尾≤−20%', '右尾≥+30%', '筆數', '2005–15', '2016–24'):
    out.append(f'\n## {m}\n' + D.groupby(['區域', '營收']).apply(agg)[m].unstack().reindex(columns=GG + ['無資料']).reindex(RG).to_markdown(floatfmt='.3f'))
# 營收的鑑別力（前 10% − 後 40%）在各區域，年區塊區間
rng = np.random.default_rng(1); res = []
for r in RG:
    S = D[D.區域 == r]; yr = S.date.dt.year; ys = np.unique(yr)
    def dif(x): return x[x.營收 == '前 10%'].x60.mean() - x[x.營收 == '後 40%'].x60.mean()
    by = {y: S[yr == y] for y in ys}; bs = [dif(pd.concat([by[y] for y in rng.choice(ys, len(ys))])) for _ in range(500)]
    res.append((r, dif(S), np.quantile(bs, .025), np.quantile(bs, .975), dif(S[S.期 == '2005–15']), dif(S[S.期 == '2016–24']),
                S[S.營收 == '前 10%'].r60.le(-.2).mean() - S[S.營收 == '後 40%'].r60.le(-.2).mean()))
out.append('\n## 營收鑑別力：前 10% − 後 40%（60 日超額，年區塊 95%）\n' + pd.DataFrame(res, columns=['區域', '差', '下界', '上界', '2005–15', '2016–24', '左尾差']).to_markdown(index=False, floatfmt='.4f'))
# 同樣用單季年增 YoY 當第二個角度
D['YoY'] = pd.cut(D.yoy, [0, .4, .8, .9, 1.0001], labels=GG).astype(str)
out.append('\n## 第二角度：近 3 月年增率（YoY）百分位，60 日超額\n' + D.groupby(['區域', 'YoY']).x60.mean().unstack()[GG].reindex(RG).to_markdown(floatfmt='.3f'))
txt = '\n'.join(out); print(txt); os.makedirs('out_rev_vol', exist_ok=True); open('out_rev_vol/結果.md', 'w').write(txt)
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 2, figsize=(15, 5)); COL = ['#d0d0d0', '#9c9c9c', '#6fa8dc', '#257de0']
for k, (m, ttl) in enumerate((('60日超額', '60 日超額（%）'), ('左尾≤−20%', '60 日左尾 ≤ −20%（%）'))):
    tb = D.groupby(['區域', '營收']).apply(agg)[m].unstack()[GG].reindex(RG) * 100; a = ax[k]; x = np.arange(len(RG))
    for i, g in enumerate(GG): a.bar(x + (i - 1.5) * .2, tb[g], .19, color=COL[i], label=f'營收創高 {g}')
    a.set_xticks(x); a.set_xticklabels([r.replace('（', '\n（').replace(' × ', '\n× ') for r in RG], fontsize=8); a.axhline(0, color='#666', lw=.7); a.set_title(ttl)
    if k == 0: a.legend(frameon=False, fontsize=8)
fig.suptitle('營收能不能分辨高波動股？各座標區域內依營收創高（R4）分組｜奇數代碼、每月第一個交易日 2005-01～2024-08', x=.01, ha='left', fontsize=11.5)
fig.text(.01, .005, '營收創高 R4＝近 3 月營收合計 ÷ 過去 24 月內最高 3 月合計 − 1，在股池內排百分位；每月 10 日前用上上月營收（不偷看）；60 日超額＝隔日開盤進、60 日後開盤出減同日股池平均。', fontsize=8, color='#666')
fig.tight_layout(rect=(0, .03, 1, .93)); fig.savefig('out_rev_vol/fig_rev_vol.png', dpi=140)
