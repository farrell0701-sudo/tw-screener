# 觀察（奇數）：2016 前後「動能 vs 低波動」偏好翻轉的原因——熱度、大盤趨勢、產業分化
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; um = wb._mask(wb.universe(min_amt_q=0.2)); T = d.T; dates = pd.DatetimeIndex(d.dates)
AP = np.asarray(wb.f('atrp', n=20).a, np.float64)
R120 = np.full_like(C, np.nan); R120[125:] = C[120:-5] / C[:-125] - 1     # 120 日報酬、跳過最近 5 日
F21 = wb._fwd(21)
SH = wb._shares()[0]; MC = SH * C; AMT = d.AMT
MG = np.asarray(wb.f('margin_chg', n=20).a, np.float64); HC = np.asarray(wb.f('holders_chg', weeks=4).a, np.float64)
tx = pd.Series(d.taiex_tr, index=dates)
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); odd = d.parity == 1
rows = []
ind = pd.Series(d.industry)
for t in idx:
    m = odd & um[t] & np.isfinite(F21[t])
    js = np.nonzero(m)[0]; f = F21[t, js]; f = f - np.nanmean(f)
    r = R120[t, js]; a = AP[t, js]
    def spread(x):
        ok = np.isfinite(x)
        if ok.sum() < 50: return np.nan
        q = pd.Series(x[ok]).rank(pct=True).to_numpy(); ff = f[ok]
        return np.nanmean(ff[q > .8]) - np.nanmean(ff[q <= .2])
    mom = spread(r); lowv = -spread(a)
    # 熱度：20 日全市場週轉率（成交金額 ÷ 市值，全股池）
    U = np.nonzero(um[t])[0]; turn = np.nansum(np.nanmean(AMT[t - 19:t + 1, U], 0)) / np.nansum(MC[t, U])
    mg = np.nanmedian(MG[t, U]); hc = np.nanmedian(HC[t, U])
    st = tx.iloc[t] / tx.iloc[max(t - 504, 0)] - 1
    r63 = pd.Series(C[t, U] / C[t - 63, U] - 1, index=U); g = r63.groupby(ind.iloc[U].values).mean(); disp = g.std()
    rows.append((dates[t], mom, lowv, turn, mg, hc, st, disp))
M = pd.DataFrame(rows, columns=['date', '動能價差', '低波動價差', '週轉率', '融資變化', '股東數變化', '大盤24月', '產業分化']).set_index('date')
M['期'] = np.where(M.index < '2016-01-01', '2005–15', '2016–24')
Y = M.groupby(M.index.year).agg({'動能價差': 'mean', '低波動價差': 'mean', '週轉率': 'mean', '融資變化': 'mean', '股東數變化': 'mean', '大盤24月': 'mean', '產業分化': 'mean'})
Y['期'] = np.where(Y.index < 2016, '2005–15', '2016–24')
out = ['# 2016 前後翻轉的原因（奇數、每月取樣 2005-01～2024-08；價差＝下 21 日報酬，前 20% − 後 20%）\n']
out.append('## 兩期平均（月）\n' + M.groupby('期')[['動能價差', '低波動價差', '週轉率', '融資變化', '股東數變化', '大盤24月', '產業分化']].mean().to_markdown(floatfmt='.4f'))
out.append(f"\n動能價差 t 值：2005–15 {M[M.期 == '2005–15'].動能價差.mean() / M[M.期 == '2005–15'].動能價差.std() * np.sqrt((M.期 == '2005–15').sum()):.2f}、2016–24 {M[M.期 == '2016–24'].動能價差.mean() / M[M.期 == '2016–24'].動能價差.std() * np.sqrt((M.期 == '2016–24').sum()):.2f}；低波動 t 值 {M[M.期 == '2005–15'].低波動價差.mean() / M[M.期 == '2005–15'].低波動價差.std() * np.sqrt((M.期 == '2005–15').sum()):.2f}／{M[M.期 == '2016–24'].低波動價差.mean() / M[M.期 == '2016–24'].低波動價差.std() * np.sqrt((M.期 == '2016–24').sum()):.2f}")
out.append('\n## 逐年\n' + Y.drop(columns='期').to_markdown(floatfmt='.3f'))
res = []
for x in ['週轉率', '融資變化', '股東數變化', '大盤24月', '產業分化']:
    for yv in ['動能價差', '低波動價差']:
        row = [x, yv]
        for p in ('全部', '2005–15', '2016–24'):
            S = M if p == '全部' else M[M.期 == p]; S = S[[x, yv]].dropna()
            row.append(S.corr(method='spearman').iloc[0, 1] if len(S) > 20 else np.nan)
        res.append(row)
out.append('\n## 月資料相關（Spearman；解釋變數為當月可知、價差為下個月）\n' + pd.DataFrame(res, columns=['解釋變數', '價差', '全部', '2005–15 內', '2016–24 內']).to_markdown(index=False, floatfmt='.2f'))
# 依大盤 24 月漲幅三分位（全期切點），各期內
M['大盤狀態'] = pd.qcut(M.大盤24月, 3, labels=['弱', '中', '強'])
out.append('\n## 依大盤過去 24 月漲幅三分位（全期切點）：動能價差（月平均）\n' + M.pivot_table(index='大盤狀態', columns='期', values='動能價差', aggfunc='mean', observed=True).to_markdown(floatfmt='.4f') +
           '\n\n月數\n' + M.pivot_table(index='大盤狀態', columns='期', values='動能價差', aggfunc='size', observed=True).to_markdown())
out.append('\n## 同上：低波動價差\n' + M.pivot_table(index='大盤狀態', columns='期', values='低波動價差', aggfunc='mean', observed=True).to_markdown(floatfmt='.4f'))
M['熱度'] = pd.qcut(M.週轉率, 3, labels=['冷', '中', '熱'])
out.append('\n## 依週轉率三分位（全期切點）：動能價差\n' + M.pivot_table(index='熱度', columns='期', values='動能價差', aggfunc='mean', observed=True).to_markdown(floatfmt='.4f') +
           '\n\n月數\n' + M.pivot_table(index='熱度', columns='期', values='動能價差', aggfunc='size', observed=True).to_markdown())
# 迴歸：動能價差 ~ 期別 + 大盤24月 + 週轉率 + 產業分化（標準化）
Z = M[['動能價差', '大盤24月', '週轉率', '產業分化']].dropna().copy(); Z['後期'] = (Z.index >= '2016-01-01').astype(float)
for c in ['大盤24月', '週轉率', '產業分化']: Z[c] = (Z[c] - Z[c].mean()) / Z[c].std()
X = np.column_stack([np.ones(len(Z)), Z[['後期', '大盤24月', '週轉率', '產業分化']].to_numpy()]); yv = Z.動能價差.to_numpy()
b, *_ = np.linalg.lstsq(X, yv, rcond=None); e = yv - X @ b; s2 = e @ e / (len(yv) - X.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
X0 = np.column_stack([np.ones(len(Z)), Z[['後期']].to_numpy()]); b0, *_ = np.linalg.lstsq(X0, yv, rcond=None)
out.append('\n## 迴歸：月動能價差 ＝ 常數 ＋ 後期 ＋ 大盤24月 ＋ 週轉率 ＋ 產業分化（後三者標準化；一般標準誤，月資料有自相關，僅供參考）\n' +
           pd.DataFrame({'係數': b, 't': b / se}, index=['常數', '後期（2016–24）', '大盤 24 月', '週轉率', '產業分化']).to_markdown(floatfmt='.4f') +
           f'\n\n只放「後期」時係數 {b0[1]:+.4f}；加入三個變數後 {b[1]:+.4f}（被解釋掉 {1 - b[1] / b0[1]:.0%}）')
txt = '\n'.join(out); print(txt); os.makedirs('out_regime', exist_ok=True); open('out_regime/結果.md', 'w').write(txt); M.to_pickle('/home/claude/tw-screener/lab/cache/regime_why.pkl')
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9, 'axes.spines.top': False})
fig, ax = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
cm = M[['動能價差', '低波動價差']].cumsum() * 100
ax[0].plot(cm.index, cm.動能價差, color='#257de0', lw=1.8, label='動能價差累計（120 日贏家 − 輸家）'); ax[0].plot(cm.index, cm.低波動價差, color='#2ca58d', lw=1.8, label='低波動價差累計（低 ATR − 高 ATR）')
ax[0].axvline(pd.Timestamp('2016-01-01'), color='#999', ls='--', lw=.8); ax[0].legend(frameon=False, fontsize=8); ax[0].set_ylabel('累計（百分點）'); ax[0].set_title('動能與低波動的月價差累計（奇數代碼）', loc='left')
ax[1].plot(M.index, M.週轉率 * 100, color='#f2b134', lw=1.4, label='全市場 20 日週轉率（成交額 ÷ 市值，%）'); ax[1].legend(frameon=False, fontsize=8, loc='upper left'); b2 = ax[1].twinx()
b2.plot(M.index, M.大盤24月 * 100, color='#222', lw=1.1, label='加權報酬指數過去 24 月漲幅（%，右軸）'); b2.legend(frameon=False, fontsize=8, loc='upper right'); b2.spines['top'].set_visible(False)
ax[2].plot(M.index, M.產業分化 * 100, color='#c0392b', lw=1.2, label='產業間 3 個月報酬標準差（%）'); ax[2].legend(frameon=False, fontsize=8)
for a in ax: a.axvline(pd.Timestamp('2016-01-01'), color='#999', ls='--', lw=.8)
fig.tight_layout(); fig.savefig('out_regime/fig_regime.png', dpi=140)
