# 觀察（奇數）：QT 段內進場時點——第 1／3／5／10 天 vs 段內隨機一天
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C, O = d.C, d.O; um = wb._mask(wb.universe(min_amt_q=0.2)); T = d.T
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
DH = C / pd.DataFrame(C).rolling(50, min_periods=45).max().to_numpy() - 1
QT = np.isfinite(SP) & np.isfinite(AP) & (((SP >= 10) & (AP < 2.5)) | ((SP >= 30) & (SP < 50) & (AP >= 2.5) & (AP < 4.26))) & um
F = {h: wb._fwd(h) for h in (20, 60)}; Bm = {h: np.nanmean(np.where(um, F[h], np.nan), 1) for h in F}
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-08-31'), 'right')
def ft(t, j, H=60):
    e = O[t + 1, j]
    if not np.isfinite(e) or e <= 0: return np.nan
    for v in C[t + 1:t + 1 + H, j] / e - 1:
        if np.isfinite(v):
            if v >= .1: return 1.
            if v <= -.1: return 0.
    return np.nan
rng = np.random.default_rng(7); rows = []
for j in np.nonzero(d.parity == 1)[0]:
    q = QT[:, j]; t = BEG; last_seg_start = -99
    while t < END:
        if not q[t]: t += 1; continue
        s = t
        while t < T and q[t]: t += 1
        L = t - s; gap_ok = s - last_seg_start >= 20; last_seg_start = s
        def add(k, nm):
            tt = s + k - 1
            if tt < END and np.isfinite(F[60][tt, j]): rows.append((nm, tt, j, L, k, gap_ok))
        for k, nm in ((1, '第 1 天'), (3, '第 3 天'), (5, '第 5 天'), (10, '第 10 天')):
            if L >= k: add(k, nm)
        if L >= 3:
            k = int(rng.integers(1, L + 1)); add(k, '段內隨機一天')
            if DH[s + 2, j] >= -.03: add(3, '第 3 天且距 50 日高 ≤3%')
D = pd.DataFrame(rows, columns=['版本', 't', 'j', '段長', '第幾天', '冷卻20日']); t_, j_ = D.t.to_numpy(), D.j.to_numpy()
D['x20'] = F[20][t_, j_] - Bm[20][t_]; D['x60'] = F[60][t_, j_] - Bm[60][t_]; D['r60'] = F[60][t_, j_] - .0077
D['先漲'] = [ft(a, b) for a, b in zip(t_, j_)]; D['date'] = d.dates[t_]; D['期'] = np.where(D.date < '2016-01-01', '2005–15', '2016–24')
order = ['第 1 天', '第 3 天', '第 5 天', '第 10 天', '段內隨機一天', '第 3 天且距 50 日高 ≤3%']
def agg(g): return pd.Series({'筆數': len(g), '段長中位': g.段長.median(), '20日超額': g.x20.mean(), '60日超額': g.x60.mean(), '淨勝率': (g.r60 > 0).mean(), '左尾≤−20%': (g.r60 <= -.2).mean(),
                              '右尾≥+30%': (g.r60 >= .3).mean(), '先+10%比': g.先漲.mean(), '2005–15': g[g.期 == '2005–15'].x60.mean(), '2016–24': g[g.期 == '2016–24'].x60.mean()})
out = ['# QT 段內進場時點（奇數 2005-01～2024-08；QT 段＝連續在 QT 的日子；隔日開盤進場）\n', '## 全部段\n' + D.groupby('版本').apply(agg).reindex(order).to_markdown(floatfmt='.3f'),
       '\n## 同檔 20 日內只取第一段（減少來回進出）\n' + D[D.冷卻20日].groupby('版本').apply(agg).reindex(order).to_markdown(floatfmt='.3f')]
R = D[D.版本 == '段內隨機一天']; out.append(f'\n隨機日落在段內第幾天：中位 {R.第幾天.median():.0f}、25～75% {R.第幾天.quantile(.25):.0f}～{R.第幾天.quantile(.75):.0f}；段長 ≥3 的段共 {len(R)} 段、段長中位 {R.段長.median():.0f} 日、段長 3～5 日占 {(R.段長 <= 5).mean():.0%}')
# 第 3 天 − 隨機（同一批段，配對）＋年區塊
P = D[D.版本.isin(['第 3 天', '段內隨機一天'])].pivot_table(index=['j', 'date'] if False else ['j', '段長', 't'], columns='版本', values='x60')
E3 = D[D.版本 == '第 3 天'].set_index(['j', '段長']); RR = D[D.版本 == '段內隨機一天'].set_index(['j', '段長'])
pair = pd.DataFrame({'E3': D[D.版本 == '第 3 天'].x60.values, 'RND': D[D.版本 == '段內隨機一天'].x60.values, 'yr': D[D.版本 == '第 3 天'].date.dt.year.values}) if (D.版本 == '第 3 天').sum() == (D.版本 == '段內隨機一天').sum() else None
if pair is not None:
    pair['d'] = pair.E3 - pair.RND; ys = np.unique(pair.yr); by = {y: pair[pair.yr == y].d for y in ys}
    bs = [pd.concat([by[y] for y in rng.choice(ys, len(ys))]).mean() for _ in range(1000)]
    out.append(f'\n第 3 天 − 同段隨機一天（配對，60 日超額）：{pair.d.mean():+.2%}（年區塊 95% {np.quantile(bs, .025):+.2%}～{np.quantile(bs, .975):+.2%}）；兩期 {pair[pair.yr < 2016].d.mean():+.2%}／{pair[pair.yr >= 2016].d.mean():+.2%}')
# 依段長分組（第 3 天當下不知道段長＝事後分組，只描述）
D['段長組'] = pd.cut(D.段長, [2, 5, 10, 20, 60, 9999], labels=['3～5', '6～10', '11～20', '21～60', '60+'])
out.append('\n## 第 3 天進場依「事後段長」（後見之明，只說明來回雜訊的影響）\n' + D[D.版本 == '第 3 天'].groupby('段長組', observed=True).apply(agg)[['筆數', '60日超額', '左尾≤−20%', '先+10%比']].to_markdown(floatfmt='.3f'))
# 第 N 天曲線（1～20）
cur = []
for j in []: pass
txt = '\n'.join(out); print(txt); os.makedirs('out_qt', exist_ok=True); open('out_qt/結果_進場時點.md', 'w').write(txt); D.to_pickle('/home/claude/tw-screener/lab/cache/qt_entry_day.pkl')
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6)); A = D.groupby('版本').apply(agg).reindex(order); x = np.arange(len(order))
col = ['#bbbbbb', '#257de0', '#6fa8dc', '#9fc5f0', '#f2b134', '#1f4e8c']
for k, (m, ttl, sc) in enumerate((('60日超額', '60 日超額（%）', 100), ('左尾≤−20%', '左尾 ≤ −20%（%）', 100), ('先+10%比', '60 日內先碰 +10%（%）', 100))):
    a = ax[k]; a.bar(x, A[m] * sc, color=col)
    for xx, v in zip(x, A[m] * sc): a.text(xx, v + (.05 if k == 0 else .3), f'{v:.1f}', ha='center', fontsize=8)
    a.set_xticks(x); a.set_xticklabels([o.replace('且', '\n且') for o in order], fontsize=7.5, rotation=20); a.set_title(ttl)
    if k == 2: a.set_ylim(40, 80)
fig.suptitle('QT 段內什麼時候進場？第 1／3／5／10 天 vs 段內隨機一天｜奇數代碼、2005-01～2024-08', x=.01, ha='left', fontsize=11.5)
fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig('out_qt/fig_qt_entry_day.png', dpi=140)
