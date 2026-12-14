# 觀察（奇數）：①QT 第 3 天的事前指標能否預測段長／表現 ②T_ld≥6／≥8 在二維格的落點與格內增量
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; um = wb._mask(wb.universe(min_amt_q=0.2)); T = d.T
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
DH = C / pd.DataFrame(C).rolling(50, min_periods=45).max().to_numpy() - 1; TL = np.asarray(wb.f('tld').a, np.float64)
R20 = np.full_like(C, np.nan); R20[20:] = C[20:] / C[:-20] - 1
QT = np.isfinite(SP) & np.isfinite(AP) & (((SP >= 10) & (AP < 2.5)) | ((SP >= 30) & (SP < 50) & (AP >= 2.5) & (AP < 4.26))) & um
f60 = wb._fwd(60); b60 = np.nanmean(np.where(um, f60, np.nan), 1)
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-08-31'), 'right')
def margin(sp, ap):  # ATR 離 QT 上緣的距離（百分點）；價差離下緣的距離
    if sp >= 30 and sp < 50 and ap >= 2.5: return 4.26 - ap, min(sp - 30, 50 - sp)
    return 2.5 - ap, sp - 10
rows = []
for j in np.nonzero(d.parity == 1)[0]:
    q = QT[:, j]; t = BEG; starts = []; last_end = -999
    while t < END:
        if not q[t]: t += 1; continue
        s = t
        while t < T and q[t]: t += 1
        L = t - s; tt = s + 2
        if L >= 3 and tt < END and np.isfinite(f60[tt, j]):
            am, sm = margin(SP[tt, j], AP[tt, j])
            rows.append((tt, j, L, SP[tt, j], AP[tt, j], am, sm, DH[tt, j], R20[tt, j], TL[tt, j], sum(1 for x in starts if x >= s - 60), s - last_end, f60[tt, j] - b60[tt], f60[tt, j] - .0077))
        starts.append(s); last_end = t
D = pd.DataFrame(rows, columns=['t', 'j', '段長', '價差', 'ATR', 'ATR離邊界', '價差離邊界', '距50日高', '20日漲幅', 'T_ld', '過去60日進QT次數', '距上次離開天數', 'x60', 'r60'])
D['date'] = d.dates[D.t]; D['期'] = np.where(D.date < '2016-01-01', '2005–15', '2016–24')
out = [f'# ① QT 第 3 天的事前指標 vs 段長與表現（奇數、{len(D)} 段）\n']
summ = []
for k in ['價差', 'ATR', 'ATR離邊界', '價差離邊界', '距50日高', '20日漲幅', 'T_ld', '過去60日進QT次數', '距上次離開天數']:
    x = D[[k, '段長', 'x60', 'r60', '期']].dropna()
    if k == '過去60日進QT次數': x['q'] = pd.cut(x[k], [-1, 0, 1, 2, 99], labels=['0 次', '1 次', '2 次', '3+ 次'])
    else: x['q'] = pd.qcut(x[k].rank(method='first'), 5, labels=['Q1 低', 'Q2', 'Q3', 'Q4', 'Q5 高'])
    g = x.groupby('q', observed=True).agg(筆數=('段長', 'size'), 段長中位=('段長', 'median'), 短段比例=('段長', lambda s: (s <= 5).mean()), 長段比例=('段長', lambda s: (s >= 21).mean()),
                                         六十日超額=('x60', 'mean'), 左尾=('r60', lambda s: (s <= -.2).mean()), 前期=('x60', lambda s: s[x.loc[s.index, '期'] == '2005–15'].mean()), 後期=('x60', lambda s: s[x.loc[s.index, '期'] == '2016–24'].mean()))
    out.append(f'\n## {k}\n' + g.to_markdown(floatfmt='.3f'))
    summ.append((k, x[[k, '段長']].corr(method='spearman').iloc[0, 1], g.短段比例.iloc[0] - g.短段比例.iloc[-1], g.六十日超額.iloc[-1] - g.六十日超額.iloc[0]))
out.insert(1, '## 摘要：與段長的 Spearman 相關、最低組 − 最高組短段比例、最高組 − 最低組 60 日超額\n' + pd.DataFrame(summ, columns=['指標', '與段長相關', '短段比例差（低−高）', '60日超額差（高−低）']).to_markdown(index=False, floatfmt='.3f'))
# ② T_ld ≥6／≥8 在二維格
M = pd.read_pickle('/home/claude/tw-screener/lab/cache/M476.pkl'); M = M[M.par == 1].copy(); M['期'] = np.where(M.date < '2016-01-01', '2005–15', '2016–24')
SL = ['< −10%', '−10～0', '0～5', '5～10', '10～20', '20～30', '30～50', '50%+']; VL = ['V1', 'V2', 'V3', 'V4', 'V5']
M['QT'] = ((M.p >= 4) & (M.w <= 1)) | ((M.p == 6) & (M.w.isin([2, 3])))
out.append(f'\n# ② T_ld ≥6／≥8 的落點（奇數、每月取樣 {len(M)} 筆）')
for thr in (6, 8):
    S = M[M.tld >= thr]; dist = S.pivot_table(index='p', columns='w', values='x60', aggfunc='size').reindex(index=range(8), columns=range(5)) / len(S)
    out.append(f'\n## T_ld ≥{thr}：落點分布（占比；共 {len(S)} 筆，QT 內 {S.QT.mean():.0%}）\n' + dist.set_axis(SL).set_axis(VL, axis=1).to_markdown(floatfmt='.3f'))
    cell = []
    for (p, w), g in M.groupby(['p', 'w']):
        a = g[g.tld >= thr]
        if len(a) < 60: continue
        cell.append(dict(格=f'{SL[p]} {VL[w]}', T_ld筆數=len(a), 同格全部筆數=len(g), 占同格=len(a) / len(g), T_ld超額=a.x60.mean(), 同格全部=g.x60.mean(), 同格其他=g[g.tld < thr].x60.mean(),
                         差_vs其他=a.x60.mean() - g[g.tld < thr].x60.mean(), T_ld左尾=a.ltail.mean(), 其他左尾=g[g.tld < thr].ltail.mean()))
    out.append(f'\n## T_ld ≥{thr}：各格 vs 同格其他（T_ld 筆數 ≥ 60）\n' + pd.DataFrame(cell).sort_values('T_ld筆數', ascending=False).to_markdown(index=False, floatfmt='.3f'))
    # 以格加權的「落點效果」vs「格內增量」分解
    g_all = M.groupby(['p', 'w']).x60.mean(); S2 = S.assign(格平均=[g_all[(p, w)] for p, w in zip(S.p, S.w)])
    out.append(f'\n**分解（T_ld ≥{thr}）**：T_ld 訊號平均 {S.x60.mean():+.2%} ＝ 全體平均 {M.x60.mean():+.2%} ＋ 落點效果 {S2.格平均.mean() - M.x60.mean():+.2%} ＋ 格內增量 {S.x60.mean() - S2.格平均.mean():+.2%}；左尾 {S.ltail.mean():.1%} vs 同落點期望 {S.assign(gl=[M.groupby(["p","w"]).ltail.mean()[(p, w)] for p, w in zip(S.p, S.w)]).gl.mean():.1%}；兩期格內增量 ' +
               '／'.join(f'{(S[S.期 == pe].x60.mean() - S2[S2.期 == pe].格平均.mean()):+.2%}' for pe in ('2005–15', '2016–24')))
    out.append(f'QT 內 vs QT 外：T_ld ≥{thr} 在 QT 內 {S[S.QT].x60.mean():+.2%}（{S.QT.sum()} 筆、左尾 {S[S.QT].ltail.mean():.1%}）vs QT 外 {S[~S.QT].x60.mean():+.2%}（{(~S.QT).sum()} 筆、左尾 {S[~S.QT].ltail.mean():.1%}）；QT 全部 {M[M.QT].x60.mean():+.2%}')
txt = '\n'.join(out); print(txt); open('out_qt/結果_段長預測與TLD落點.md', 'w').write(txt)
# 圖：T_ld≥8 落點占比熱圖 + 格內增量
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9})
fig, ax = plt.subplots(1, 3, figsize=(17, 6.2))
for k, thr in enumerate((6, 8)):
    S = M[M.tld >= thr]; dist = S.pivot_table(index='p', columns='w', values='x60', aggfunc='size').reindex(index=range(8), columns=range(5)) / len(S) * 100
    inc = pd.DataFrame(index=range(8), columns=range(5), dtype=float)
    for (p, w), g in M.groupby(['p', 'w']):
        a = g[g.tld >= thr]
        if len(a) >= 60: inc.loc[p, w] = (a.x60.mean() - g[g.tld < thr].x60.mean()) * 100
    a = ax[k]; V = dist.to_numpy()[::-1]; a.imshow(V, cmap='Blues', aspect='auto', vmin=0)
    for (y, x), v in np.ndenumerate(V):
        if np.isfinite(v) and v >= .3:
            iv = inc.to_numpy()[::-1][y, x]; a.text(x, y, f'{v:.0f}%' + (f'\n格內 {iv:+.1f}' if np.isfinite(iv) else ''), ha='center', va='center', fontsize=8)
    for si, ai in {(4, 0), (4, 1), (5, 0), (5, 1), (6, 0), (6, 1), (7, 0), (7, 1), (6, 2), (6, 3)}: a.add_patch(plt.Rectangle((ai - .5, 7 - si - .5), 1, 1, fill=False, ec='#1f4e8c', lw=1.6))
    a.set_xticks(range(5)); a.set_xticklabels(VL); a.set_yticks(range(8)); a.set_yticklabels(SL[::-1]); a.set_title(f'T_ld ≥{thr} 落點占比（格內＝與同格其他股 60 日超額差，點）')
x = D.dropna(subset=['過去60日進QT次數']); g = x.groupby(pd.cut(x['過去60日進QT次數'], [-1, 0, 1, 2, 99], labels=['0', '1', '2', '3+']), observed=True).agg(短=('段長', lambda s: (s <= 5).mean()), 超額=('x60', 'mean'))
a = ax[2]; a.bar(g.index.astype(str), g.短 * 100, color='#f2b134', label='3～5 日短段比例（%）'); b = a.twinx(); b.plot(g.index.astype(str), g.超額 * 100, 'o-', color='#1f4e8c', label='60 日超額（%，右軸）')
a.set_xlabel('過去 60 日進入 QT 的次數（第 3 天當下）'); a.set_title('來回進出越多 → 短段越多？'); a.legend(loc='upper left', frameon=False, fontsize=8); b.legend(loc='upper right', frameon=False, fontsize=8)
fig.suptitle('T_ld 高的訊號落在哪裡？QT 第 3 天的段長預測｜奇數代碼（藍框＝QT 穩勢區）', x=.01, ha='left', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig('out_qt/fig_tld_qt.png', dpi=140)
