# 觀察（觀察期，奇數代碼，進入事件 2005-01～2024-05）：階梯（價差％×波動％）的格子移動——停留多久、往哪去、離開後報酬、階梯進出 vs 固定 60 日
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
um = wb._mask(wb.universe(min_amt_q=0.2)); C = d.C
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
sb = np.digitize(np.nan_to_num(SP, nan=-999), [-10, 0, 5, 10, 20, 30, 50]); vb = np.digitize(np.nan_to_num(AP, nan=99), [1.80, 2.50, 3.24, 4.26])   # sb: 0:<−10 … 4:10–20,5:20–30,6:30–50,7:50+；vb 0..4
STAIR = ((sb == 4) & (vb <= 1)) | ((sb == 5) & (vb == 1)) | ((sb == 6) & ((vb == 1) | (vb == 2)))
ok = np.isfinite(SP) & np.isfinite(AP) & np.isfinite(C)
def dest(t, j):
    s, v = sb[t, j], vb[t, j]
    if s >= 7: return '漲過頭（價差 ≥50%）'
    if s <= 3: return '跌回（價差 <10%）'
    if v >= 3: return '波動變大（V4／V5）'
    if s == 5 and v == 0: return '價差 20～30%＋V1'
    if s == 6 and v == 0: return '價差 30～50%＋V1'
    return '價差 10～50% 其他（V3 等）'
O1 = np.full((T, N), np.nan); O1[:-1] = d.O[1:]; Of = d.Ofill
f20, f60 = wb._fwd(20), wb._fwd(60); b20 = np.nanmean(np.where(um, f20, np.nan), axis=1); b60 = np.nanmean(np.where(um, f60, np.nan), axis=1)
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-05-31'), 'right')
rows = []
for j in np.nonzero(d.parity == 1)[0]:
    st = STAIR[:, j] & ok[:, j]; out_run = 99; t = 0
    while t < T:
        if not ok[t, j]: t += 1; continue
        if not st[t]: out_run += 1; t += 1; continue
        if out_run >= 5 and BEG <= t < END and um[t, j]:
            # 寬鬆離開：第一個不在日；確認離開：連續 3 日不在的第 3 日
            e1 = next((k for k in range(t + 1, min(T, t + 250)) if ok[k, j] and not st[k]), None)
            e3 = None; run = 0
            for k in range(t + 1, min(T, t + 250)):
                if not ok[k, j]: continue
                run = run + 1 if not st[k] else 0
                if run == 3: e3 = k; break
            if e1 is not None and e3 is not None and e3 + 61 < T:
                first_out = e3 - 2
                rows.append(dict(t=t, j=j, 寬鬆離開=e1, 確認離開=e3, 停留寬鬆=e1 - t, 停留確認=first_out - t, 去向=dest(first_out, j), 去向確認日=dest(e3, j),
                                 進場x60=f60[t, j] - b60[t], 進場r60=f60[t, j] - 0.0077,
                                 階梯進出r=Of[e3 + 1, j] / O1[t, j] - 1 - 0.0077, 階梯進出天=e3 + 1 - (t + 1),
                                 離開後x20=f20[e3, j] - b20[e3], 離開後x60=f60[e3, j] - b60[e3], 離開後r60=f60[e3, j] - 0.0077))
        out_run = 0
        t += 1
        while t < T and (not ok[t, j] or st[t]): t += 1          # 跳過本段在階梯內的日子
E = pd.DataFrame(rows); E['date'] = d.dates[E.t]
L_ = [f'# 階梯格子移動（奇數、進入事件 2005-01～2024-05、{len(E)} 筆；進入＝連續 ≥5 日不在階梯後首日；確認離開＝連續 3 日不在的第 3 日）\n']
q = lambda s: f'中位 {s.median():.0f} 日、25%～75% {s.quantile(.25):.0f}～{s.quantile(.75):.0f}、90% {s.quantile(.9):.0f}'
L_ += [f'- 停留天數（寬鬆）：{q(E.停留寬鬆)}', f'- 停留天數（確認）：{q(E.停留確認)}；1 日內就離開 {(E.停留寬鬆 <= 1).mean():.0%}']
agg = lambda g: pd.Series({'筆數': len(g), '占比': len(g) / len(E), '停留中位': g.停留確認.median(), '離開後20日超額': g.離開後x20.mean(), '離開後60日超額': g.離開後x60.mean(),
                           '離開後60日跌>20%': (g.離開後r60 <= -0.2).mean(), '階梯進出淨報酬': g.階梯進出r.mean(), '進場固定60日淨': g.進場r60.mean(),
                           '2005–15 離開後60日': g[g.date <= '2015-12-31'].離開後x60.mean(), '2016–24 離開後60日': g[g.date >= '2016-01-01'].離開後x60.mean()})
G = E.groupby('去向').apply(agg).sort_values('占比', ascending=False)
L_.append('\n## 依去向（確認離開時第一個不在日的格子）\n' + G.to_markdown(floatfmt='.3f'))
# 階梯進出 vs 固定 60 日（同一批進入事件）
cmp = pd.Series({'筆數': len(E), '階梯進出：平均淨報酬': E.階梯進出r.mean(), '階梯進出：中位': E.階梯進出r.median(), '階梯進出：淨勝率': (E.階梯進出r > 0).mean(),
                 '階梯進出：平均持有日': E.階梯進出天.mean(), '階梯進出：每日淨效率 bp': (E.階梯進出r / E.階梯進出天.clip(lower=1)).mean() * 1e4,
                 '固定 60 日：平均淨報酬': E.進場r60.mean(), '固定 60 日：中位': E.進場r60.median(), '固定 60 日：淨勝率': (E.進場r60 > 0).mean(), '固定 60 日：每日淨效率 bp': E.進場r60.mean() / 60 * 1e4,
                 '階梯進出 跌≤−10%': (E.階梯進出r <= -0.1).mean(), '固定 60 日 跌≤−20%': (E.進場r60 <= -0.2).mean()})
L_.append('\n## 同一批進入事件：階梯進出 vs 固定持有 60 日\n' + cmp.to_frame('值').to_markdown(floatfmt='.4f'))
E['停留帶'] = pd.cut(E.停留確認, [-1, 2, 5, 10, 20, 40, 250], labels=['≤2 日', '3–5', '6–10', '11–20', '21–40', '41+'])
L_.append('\n## 依停留長度（事後才知，只描述）\n' + E.groupby('停留帶', observed=True).apply(agg).drop(columns=['占比']).to_markdown(floatfmt='.3f'))
# 月取樣轉移矩陣：今天的狀態 → 20 日後的狀態
def state(t, j):
    if not ok[t, j]: return np.nan
    if STAIR[t, j]: return '階梯'
    s, v = sb[t, j], vb[t, j]
    if v >= 3: return '高波動 V4–V5'
    if s <= 3: return '價差 <10%'
    if s >= 7: return '價差 ≥50%'
    return '價差 10～50% 其他'
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); tr = []
for t in idx:
    if t + 20 >= T: continue
    for j in np.nonzero(um[t] & (d.parity == 1))[0]: tr.append((state(t, j), state(t + 20, j)))
TM = pd.crosstab(pd.Series([a for a, b in tr], name='現在'), pd.Series([b for a, b in tr], name='20 日後'), normalize='index')
L_.append('\n## 月取樣轉移機率（現在 → 20 日後，列加總＝1）\n' + TM.to_markdown(floatfmt='.2f'))
txt = '\n'.join(L_); print(txt); open('out_tld6/結果_格子移動.md', 'w').write(txt); E.to_pickle('/home/claude/tw-screener/lab/cache/stair_migration.pkl')
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
a = ax[0]; a.hist(E.停留確認.clip(upper=120), bins=np.arange(0, 122, 3), color=BLUE); a.axvline(E.停留確認.median(), color=ORANGE, ls='--')
a.set_title(f'停留天數（確認版；中位 {E.停留確認.median():.0f} 日）'); a.set_xlabel('天'); a.set_yticks([])
a = ax[1]; y = np.arange(len(G)); a.barh(y, G['離開後60日超額'] * 100, color=[ORANGE if v < 0 else BLUE for v in G['離開後60日超額']])
for yi, v, s, n in zip(y, G['離開後60日超額'] * 100, G['占比'], G['筆數']): a.text(v, yi, f' {v:+.2f}%（{s:.0%}）', va='center', fontsize=7.5, color=INK)
a.set_yticks(y, G.index, fontsize=8); a.invert_yaxis(); a.axvline(0, color=INK2, lw=.8); a.set_title('離開後 60 日超額（%），括號＝去向占比')
a = ax[2]; im = a.imshow(TM.to_numpy(), cmap='Blues', vmin=0, vmax=1)
for i in range(TM.shape[0]):
    for k in range(TM.shape[1]): a.text(k, i, f'{TM.iat[i, k]:.0%}', ha='center', va='center', fontsize=8, color='white' if TM.iat[i, k] > .5 else INK)
a.set_xticks(range(TM.shape[1]), TM.columns, rotation=30, fontsize=7.5, ha='right'); a.set_yticks(range(TM.shape[0]), TM.index, fontsize=7.5); a.set_title('現在 → 20 日後的狀態（列＝100%）')
fig.suptitle('階梯的格子移動：停多久、往哪去、離開後表現｜奇數代碼、進入事件 2005-01～2024-05', fontsize=11, x=0.01, ha='left', color=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig('out_tld6/圖9_格子移動.png', dpi=140)
