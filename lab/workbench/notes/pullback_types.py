# 觀察（觀察期，奇數代碼 2005-01～2024-08-15 事件日）：250 日高點回測後「收盤再創高」那天，依回測型態分類
# 事件日＝回測後第一次收盤 > 回測前高點 H（H 本身是 250 日收盤新高）→ 隔日開盤進場（wb._fwd，已剔除隔日漲停鎖死）
# 類別（互斥，依序判定）：
#   F 旗型：H 前 20 日內漲 ≥ 20%（旗桿）、整理 5～25 日、整理期對數收盤迴歸斜率 < 0、整理期均量 < 旗桿 10 日均量、回測深度 ≤ 旗桿漲幅一半
#   A 極短回測：深度 < 波段漲幅 × 15%（波段＝H 前 60 日最低收盤到 H），且 H→回測低點 < 10 日
#   B 短回測：深度 < 15%
#   D 其他：深度 ≥ 15%
#   0 連續創高（對照）：深度 < 3%（不算回測）
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
U = wb.universe(min_amt_q=0.2); um = wb._mask(U)
C, V = d.C, d.V.astype(np.float64)
END = np.searchsorted(d.dates, pd.Timestamp('2024-08-15'), 'right'); BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01'))
rows = []
for j in np.nonzero(d.parity == 1)[0]:
    c = C[:, j]; v = V[:, j]
    ok = np.isfinite(c)
    if ok.sum() < 300: continue
    hh = pd.Series(c).rolling(250, min_periods=200).max().to_numpy()
    H = np.nan; hd = -1; L = np.nan; ld = -1
    for t in range(T):
        if not ok[t]: continue
        if np.isnan(H):
            if c[t] >= hh[t]: H, hd, L, ld = c[t], t, c[t], t
            continue
        if t - hd > 120:                                  # 整理太久：放棄此高點，等下一個 250 日高
            H = np.nan
            if c[t] >= hh[t]: H, hd, L, ld = c[t], t, c[t], t
            continue
        if c[t] > H:
            depth = 1 - L / H
            if BEG <= t < END:
                w0 = max(0, hd - 60); w20 = max(0, hd - 20)
                swing = H / np.nanmin(c[w0:hd + 1]) - 1; pole = H / np.nanmin(c[w20:hd + 1]) - 1
                seg = c[hd:t]; s_ok = np.isfinite(seg)
                slope = np.polyfit(np.arange(len(seg))[s_ok], np.log(seg[s_ok]), 1)[0] if s_ok.sum() >= 3 else np.nan
                vr = np.nanmean(v[hd + 1:t]) / np.nanmean(v[max(0, hd - 9):hd + 1]) if t - hd > 1 else np.nan
                after = c[t + 1:t + 61]; brk = np.nanmin(after) < L if after.size and np.isfinite(after).any() else False
                rows.append((t, j, depth, ld - hd, t - hd, swing, pole, slope, vr, brk))
            H, hd, L, ld = c[t], t, c[t], t
        elif c[t] < L: L, ld = c[t], t
E = pd.DataFrame(rows, columns=['t', 'j', 'depth', 'dur', 'total', 'swing', 'pole', 'slope', 'vr', 'brk_low'])
E = E[um[E.t, E.j]].reset_index(drop=True)
# 第幾次：同一檔前 250 日內有幾次「回測（≥3%）後創高」事件
E = E.sort_values(['j', 't']); E['k'] = 0
for j, g in E[E.depth >= 0.03].groupby('j'):
    tt = g.t.to_numpy(); E.loc[g.index, 'k'] = [int(((tt < x) & (tt >= x - 250)).sum()) for x in tt]
flag = (E.pole >= 0.20) & E.total.between(5, 25) & (E.slope < 0) & (E.vr < 1) & (E.depth <= 0.5 * E.pole) & (E.depth >= 0.03)
ultra = (E.depth < 0.15 * E.swing) & (E.dur < 10) & (E.depth >= 0.03)
E['cat'] = np.select([E.depth < 0.03, flag, ultra, E.depth < 0.15], ['0 連續創高（對照）', 'F 旗型', 'A 極短回測', 'B 短回測'], 'D 其他（≥15%）')
for h in (20, 60):
    r = wb._fwd(h); rnd = np.nanmean(np.where(um, r, np.nan), axis=1)
    E[f'r{h}'] = r[E.t, E.j] - 0.0077; E[f'x{h}'] = E[f'r{h}'] + 0.0077 - rnd[E.t]
E.assign(date=d.dates[E.t], sid=d.sid[E.j]).to_pickle('/home/claude/tw-screener/lab/cache/pullback_events_all.pkl')
E = E.dropna(subset=['r60']); E['date'] = d.dates[E.t]
def summ(g):
    mon = g.groupby(g.date.dt.to_period('M')).x60.mean(); t = mon.mean() / (mon.std() / np.sqrt(len(mon)))
    yrs = g.groupby(g.date.dt.year).x60.mean()
    return pd.Series({'筆數': len(g), '深度中位': f'{g.depth.median():.1%}', '回測天數中位': g.dur.median(), '整理天數中位': g.total.median(),
                      '20日超額': f'{g.x20.mean():+.2%}', '60日淨': f'{g.r60.mean():+.2%}', '60日中位': f'{g.r60.median():+.2%}', '60日超額': f'{g.x60.mean():+.2%}', '月t': f'{t:.1f}',
                      '跌>20%': f'{(g.r60 <= -0.2).mean():.1%}', '漲>30%': f'{(g.r60 >= 0.3).mean():.1%}', '60日內破回測低': f'{g.brk_low.mean():.0%}',
                      '正年份': f'{(yrs > 0).sum()}／{len(yrs)}', '超額 2005–15': f'{g[g.date <= "2015-12-31"].x60.mean():+.2%}', '超額 2016–24': f'{g[g.date >= "2016-01-01"].x60.mean():+.2%}'})
print('### 全部\n', E.groupby('cat').apply(summ).to_markdown())
P = E[E.depth >= 0.03]
print('\n### 第一次回測（前 250 日無）vs 之後\n', P.assign(第幾次=np.where(P.k == 0, '第 1 次', '第 2 次以上')).groupby(['cat', '第幾次']).apply(summ)[['筆數', '20日超額', '60日超額', '月t', '跌>20%', '漲>30%', '超額 2016–24']].to_markdown())
# 目標外：深度分桶、整理天數分桶（不分類別）
P = P.assign(深度=pd.cut(P.depth, [0.03, 0.06, 0.10, 0.15, 0.20, 0.30, 1]), 整理天數=pd.cut(P.total, [0, 5, 10, 20, 40, 120]))
print('\n### 深度分桶\n', P.groupby('深度', observed=True).apply(summ)[['筆數', '60日超額', '月t', '跌>20%', '漲>30%', '60日內破回測低', '超額 2005–15', '超額 2016–24']].to_markdown())
print('\n### 整理天數分桶\n', P.groupby('整理天數', observed=True).apply(summ)[['筆數', '60日超額', '月t', '跌>20%', '漲>30%', '超額 2005–15', '超額 2016–24']].to_markdown())
print('\n### 旗型各條件拆開（只看回測 ≥3%、旗桿 ≥20% 者）\n')
Q = P[P.pole >= 0.2]
for nm, m in {'旗桿≥20% 全部': Q.depth > 0, '＋整理 5～25 日': Q.total.between(5, 25), '＋斜率<0': Q.total.between(5, 25) & (Q.slope < 0),
              '＋量縮': Q.total.between(5, 25) & (Q.slope < 0) & (Q.vr < 1), '＋深度≤旗桿一半（=F）': Q.total.between(5, 25) & (Q.slope < 0) & (Q.vr < 1) & (Q.depth <= 0.5 * Q.pole),
              '旗桿≥20% 但量沒縮': Q.total.between(5, 25) & (Q.vr >= 1)}.items():
    s = summ(Q[m]); print(f'{nm}：{s["筆數"]} 筆，60日超額 {s["60日超額"]}（t {s["月t"]}），跌>20% {s["跌>20%"]}，漲>30% {s["漲>30%"]}，2016–24 {s["超額 2016–24"]}')
E.to_pickle('/home/claude/tw-screener/lab/cache/pullback_types.pkl')
