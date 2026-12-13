# 觀察（奇數）：①T1「其他」為何平均最高 ②階梯優勢有多少是市場環境／beta ③籌碼（法人、散戶）×階梯 ④T1／T2 高波動訊號 × 營收創高
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; um = wb._mask(wb.universe(min_amt_q=0.2)); T, N = d.T, d.N
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
SI = np.digitize(np.nan_to_num(SP), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP), [1.80, 2.50, 3.24, 4.26])
ok = np.isfinite(SP) & np.isfinite(AP)
ST = ok & (((SI == 4) & (AI <= 1)) | ((SI == 5) & (AI == 1)) | ((SI == 6) & ((AI == 1) | (AI == 2))))
f60 = wb._fwd(60); b60 = np.nanmean(np.where(um, f60, np.nan), 1)
out = []
# ① T1 其他：獲利集中度
R = pd.read_pickle('/home/claude/tw-screener/lab/cache/strat_coords.pkl')
def conc(g):
    r = g.報酬.sort_values(ascending=False); tot = r.sum(); k = max(1, int(len(r) * .05))
    return pd.Series({'筆數': len(r), '平均': r.mean(), '中位': r.median(), '勝率': (r > 0).mean(), '前5%筆貢獻占總獲利': r.iloc[:k].sum() / tot if tot > 0 else np.nan,
                      '去掉前5%後平均': r.iloc[k:].mean(), '≥+20%比': (r >= .2).mean(), '≤−10%比': (r <= -.1).mean()})
out.append('# ① 實際交易報酬的集中度（奇數）\n' + R.groupby(['策略', '位置']).apply(conc).to_markdown(floatfmt='.3f'))
t1 = R[R.策略 == 'T1'].copy(); t1['區'] = np.select([t1.位置 == '階梯', t1.位置 == '降權點', (t1.ai >= 3) & (t1.si >= 6), t1.ai >= 3, t1.ai <= 2], ['階梯', '降權點', '高波動、價差30%+', '高波動、價差<30%', '低中波動（階梯外）'], '其他')
out.append('\n## T1 依區域\n' + t1.groupby('區').apply(conc).to_markdown(floatfmt='.3f'))
# ② 市場環境與 beta（每月取樣）
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); tr = pd.Series(d.taiex_tr)
mr = tr.pct_change().to_numpy(); M60 = np.full(T, np.nan); M60[:-61] = (tr.shift(-61) / tr.shift(-1) - 1).to_numpy()[:-61]
R1 = np.full_like(C, np.nan); R1[1:] = C[1:] / C[:-1] - 1
# 250 日 beta（每月只算取樣日）
rows = []
mv = pd.Series(mr).rolling(20).std().to_numpy() * np.sqrt(245)
for t in idx:
    js = np.nonzero((d.parity == 1) & um[t] & ok[t] & np.isfinite(f60[t]))[0]
    if t < 260: continue
    x = mr[t - 249:t + 1]; Y = R1[t - 249:t + 1, js]; m = np.isfinite(Y) & np.isfinite(x)[:, None]
    xm = np.where(m, x[:, None], np.nan); ym = np.where(m, Y, np.nan)
    cov = np.nanmean((xm - np.nanmean(xm, 0)) * (ym - np.nanmean(ym, 0)), 0); var = np.nanvar(xm, 0); beta = cov / var
    for n, j in enumerate(js): rows.append((t, j, ST[t, j], beta[n], f60[t, j]))
B_ = pd.DataFrame(rows, columns=['t', 'j', 'stair', 'beta', 'f60']); B_['mkt60'] = M60[B_.t]
B_['x60'] = B_.f60 - B_.groupby('t').f60.transform('mean')
B_['adj'] = B_.f60 - B_.beta.clip(0, 2.5) * B_.mkt60; B_['xadj'] = B_.adj - B_.groupby('t').adj.transform('mean')
B_['share'] = B_.groupby('t').stair.transform('mean'); B_['mvol'] = mv[B_.t]
mo = B_.groupby(['t', 'stair'])[['x60', 'xadj']].mean().unstack(); sp = (mo[('x60', True)] - mo[('x60', False)]).rename('差'); spa = (mo[('xadj', True)] - mo[('xadj', False)]).rename('beta調整後差')
env = pd.concat([sp, spa], axis=1); env['大盤後60日'] = M60[env.index]; env['階梯占比'] = B_.groupby('t').stair.mean(); env['大盤波動'] = mv[env.index]
env['年'] = d.dates[env.index].year
out.append(f'\n# ② 階梯 − 其他（每月 60 日超額差，奇數）\n- 平均差 {sp.mean():+.2%}；beta 調整後 {spa.mean():+.2%}；階梯平均 beta {B_[B_.stair].beta.median():.2f} vs 其他 {B_[~B_.stair].beta.median():.2f}\n')
for col, lab in (('大盤後60日', '依大盤之後 60 日漲跌（同期）'), ('階梯占比', '依當月階梯股占股池比例'), ('大盤波動', '依進場時大盤 20 日波動')):
    env['q'] = pd.qcut(env[col], 3, labels=['低', '中', '高'])
    out.append(f'\n## {lab}\n' + env.groupby('q', observed=True).agg(月數=('差', 'size'), 差=('差', 'mean'), beta調整後=('beta調整後差', 'mean'), 該變數中位=(col, 'median')).to_markdown(floatfmt='.3f'))
env['正'] = env.差 > 0; out.append(f'\n- 階梯勝出月份 {env.正.mean():.0%}；勝出年份 {(env.groupby("年").差.mean() > 0).mean():.0%}（{env.年.nunique()} 年）')
# ③ 籌碼
F = {'法人20日買超(%股本)': wb.f('inst_net', who='all', n=20, norm='shares').a, '外資持股20日變化': wb.f('foreign_hold_chg', n=20).a, '投信20日買超': wb.f('inst_net', who='trust', n=20, norm='shares').a,
     '散戶持股4週變化': wb.f('retail_chg', weeks=4).a, '千張大戶4週變化': wb.f('big_holder_chg', level='1000', weeks=4).a, '股東人數4週變化率': wb.f('holders_chg', weeks=4).a, '融資20日變化': wb.f('margin_chg', n=20).a}
F = {k: np.asarray(v, np.float64) for k, v in F.items()}
rows = []
for t in idx:
    js = np.nonzero((d.parity == 1) & um[t] & ok[t] & np.isfinite(f60[t]))[0]
    for j in js: rows.append((t, j, ST[t, j], SI[t, j], AI[t, j], f60[t, j] - b60[t], *[F[k][t, j] for k in F]))
Q = pd.DataFrame(rows, columns=['t', 'j', 'stair', 'si', 'ai', 'x60', *F]); Q['date'] = d.dates[Q.t]
Q['區'] = np.select([Q.stair, (Q.ai >= 3) & (Q.si >= 4), (Q.si >= 3)], ['階梯', '高波動、價差10%+', '價差5%+ 其他'], '價差<5%')
out.append('\n# ③ 籌碼 × 區域（每月取樣、奇數；中位數；散戶／大戶／股東數 2010 起）\n' + Q.groupby('區')[list(F)].median().to_markdown(floatfmt='.4f'))
# 各籌碼因子在各區內的分辨力（前 30% − 後 30%）
res = []
for k in F:
    for z in ['階梯', '高波動、價差10%+', '價差5%+ 其他']:
        g = Q[(Q.區 == z) & Q[k].notna()].copy()
        if len(g) < 300: continue
        g['p'] = g.groupby('t')[k].rank(pct=True)
        res.append((k, z, len(g), g[g.p > .7].x60.mean() - g[g.p <= .3].x60.mean()))
out.append('\n## 各籌碼因子在區內的分辨力（同月內百分位，前 30% − 後 30% 的 60 日超額）\n' + pd.DataFrame(res, columns=['因子', '區', '筆數', '前30%−後30%']).pivot(index='因子', columns='區', values='前30%−後30%').to_markdown(floatfmt='.4f'))
# 控制籌碼後階梯優勢是否還在：在散戶變化三分位內
for k in ('散戶持股4週變化', '法人20日買超(%股本)'):
    g = Q[Q[k].notna()].copy(); g['q'] = g.groupby('t')[k].transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=['低', '中', '高']))
    out.append(f'\n## 控制「{k}」三分位：階梯 vs 其他 60 日超額\n' + g.groupby(['q', 'stair'], observed=True).x60.mean().unstack().rename(columns={True: '階梯', False: '其他'}).to_markdown(floatfmt='.3f'))
# ④ T1／T2 高波動訊號 × 營收創高
R4 = np.asarray(wb.f('rev_high', m=3, lookback=24).a, np.float64); rk = {}
for t in R.t.unique():
    js = np.nonzero(um[t])[0]; s = pd.Series(R4[t, js], index=js).rank(pct=True); rk[t] = s
R['R4pct'] = [rk[t].get(j, np.nan) for t, j in zip(R.t, R.j)]
R['波動'] = np.where(R.ai >= 3, '高波動 V4–V5', '低中波動 V1–V3'); R['營收創高'] = np.where(R.R4pct >= .8, '前 20%', np.where(R.R4pct.notna(), '其他', '無資料'))
out.append('\n# ④ 策略訊號 × 波動 × 營收創高（R4 股池前 20%）\n' + R[R.策略.isin(['T1', 'T2'])].groupby(['策略', '波動', '營收創高']).agg(筆數=('報酬', 'size'), 實際報酬=('報酬', 'mean'), 勝率=('報酬', lambda s: (s > 0).mean()),
       低於負10=('報酬', lambda s: (s <= -.1).mean()), 六十日超額=('x60', 'mean')).to_markdown(floatfmt='.3f'))
txt = '\n'.join(out); print(txt); os.makedirs('out_stair_why', exist_ok=True); open('out_stair_why/結果.md', 'w').write(txt)
pd.to_pickle((env, Q), '/home/claude/tw-screener/lab/cache/stair_why.pkl')
