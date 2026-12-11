# 觀察（觀察期，奇數代碼）：A. 站上 6 後再確認 vs 等到 ≥8；B. T_ld 與均線價差％（EMA12−EMA200）÷EMA200 的確認
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N
um = wb._mask(wb.universe(min_amt_q=0.2)); C = d.C; TL = np.asarray(wb.f('tld').a, np.float64)
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
SP = (e12 - e200) / e200 * 100     # 均線價差 %
O1 = np.full((T, N), np.nan); O1[:-1] = d.O[1:]
f20, f60 = wb._fwd(20), wb._fwd(60); b20 = np.nanmean(np.where(um, f20, np.nan), axis=1); b60 = np.nanmean(np.where(um, f60, np.nan), axis=1)
BEG = np.searchsorted(d.dates, pd.Timestamp('2005-01-01')); END = np.searchsorted(d.dates, pd.Timestamp('2024-05-31'), 'right')
# ---------- A ----------
rows = []
for j in np.nonzero(d.parity == 1)[0]:
    armed = False; t6 = None
    for t in range(T):
        x = TL[t, j]
        if not np.isfinite(x): continue
        if x <= 2: armed = True; t6 = None; continue
        if armed and x >= 6 and t6 is None:
            t6 = t
            if BEG <= t < END and um[t, j] and t + 75 < T:
                c0 = C[t, j]; seg = C[t + 1:t + 61, j] / c0 - 1; out = '未定'
                for v in seg:
                    if not np.isfinite(v): continue
                    if v >= 0.2: out = '繼續漲'; break
                    if v <= -0.1: out = '反轉'; break
                rec = dict(j=j, t6=t, 結局=out)
                for k in (5, 10):
                    tk = t + k; rec[f'確認{k}'] = bool(np.isfinite(TL[tk, j]) and TL[tk, j] > x); rec[f'延後代價{k}'] = O1[tk, j] / O1[t, j] - 1
                t8 = next((k for k in range(t, min(T - 61, t + 120)) if np.isfinite(TL[k, j]) and TL[k, j] >= 8 and not (TL[k:k + 1, j] <= 2).any()), None)
                tl_seg = TL[t:min(T, t + 121), j]; dn = np.nonzero(tl_seg <= 2)[0]; lim = t + (dn[0] if len(dn) else 120)
                rec['t8'] = t8 if (t8 is not None and t8 <= lim) else None
                rec['延後代價8'] = O1[rec['t8'], j] / O1[t, j] - 1 if rec['t8'] is not None else np.nan
                rows.append(rec)
        if armed and x >= 6: armed = False
E = pd.DataFrame(rows)
def ev(ts, js):
    ts = np.asarray(ts, int); js = np.asarray(js, int)
    return pd.DataFrame({'x20': f20[ts, js] - b20[ts], 'x60': f60[ts, js] - b60[ts], 'r20': f20[ts, js] - 0.0077, 'r60': f60[ts, js] - 0.0077, 'date': d.dates[ts]})
def agg(g, extra=None):
    o = {'筆數': len(g), '20日超額': g.x20.mean(), '60日超額': g.x60.mean(), '60日中位(淨)': g.r60.median(), '60日淨勝率': (g.r60 > 0).mean(), '60日跌>20%': (g.r60 <= -0.2).mean(), '60日漲>30%': (g.r60 >= 0.3).mean(),
         '2005–15 60日': g[g.date <= '2015-12-31'].x60.mean(), '2016–24 60日': g[g.date >= '2016-01-01'].x60.mean()}
    if extra is not None: o.update(extra)
    return pd.Series(o)
tot = (E.結局 == '繼續漲').sum()
R = {}
g = ev(E.t6, E.j); R['① 站上 6 隔日買'] = agg(g, {'延後代價中位': 0.0, '抓到繼續漲比例': 1.0})
for k in (5, 10):
    s = E[E[f'確認{k}']]; g = ev(s.t6 + k, s.j)
    R[f'② 站上 6 後第 {k} 日 T_ld 仍較高'] = agg(g, {'延後代價中位': s[f'延後代價{k}'].median(), '抓到繼續漲比例': (s.結局 == '繼續漲').sum() / tot})
    s2 = E[~E[f'確認{k}']]; g2 = ev(s2.t6 + k, s2.j); R[f'　└ 第 {k} 日未確認（對照，不買）'] = agg(g2, {'延後代價中位': s2[f'延後代價{k}'].median(), '抓到繼續漲比例': (s2.結局 == '繼續漲').sum() / tot})
s = E[E.t8.notna()]; g = ev(s.t8.astype(int), s.j); R['③ 同一輪首次站上 8 隔日買'] = agg(g, {'延後代價中位': s.延後代價8.median(), '抓到繼續漲比例': (s.結局 == '繼續漲').sum() / tot})
RA = pd.DataFrame(R).T
conf = pd.crosstab(E.確認10, E.結局, normalize='index')
L_ = [f'# A. 站上 6 後再確認 vs 等到 8（奇數、事件 2005-01～2024-05；{len(E)} 個站上 6 事件；進場皆隔日開盤；延後代價＝從①進場價到該規則進場價的漲幅）\n', RA.to_markdown(floatfmt='.3f'),
      '\n第 10 日確認與否 × 事後結局（列比例）\n' + conf.to_markdown(floatfmt='.2f')]
# ---------- B ----------
D10 = lambda A_: A_ - np.vstack([np.full((10, N), np.nan), A_[:-10]])
dT, dS = D10(TL), D10(SP)
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); rows = []
for t in idx:
    js = np.nonzero(um[t] & (TL[t] >= 4) & np.isfinite(dT[t]) & np.isfinite(dS[t]) & np.isfinite(f60[t]))[0]
    for j in js:
        q = ('T_ld↑' if dT[t, j] > 0 else 'T_ld↓') + '｜價差↑' if dS[t, j] > 0 else ('T_ld↑' if dT[t, j] > 0 else 'T_ld↓') + '｜價差↓'
        tl_f = TL[t + 1:t + 61, j]; brk = bool(np.nanmin(tl_f) < 3) if np.isfinite(tl_f).any() else np.nan
        rows.append((t, j, q, f20[t, j] - b20[t], f60[t, j] - b60[t], f60[t, j] - 0.0077, brk, TL[t, j], SP[t, j]))
B_ = pd.DataFrame(rows, columns=['t', 'j', '象限', 'x20', 'x60', 'r60', '轉弱', 'tld', 'sp']); B_['date'] = d.dates[B_.t]
def aggB(g): return agg(g, {'60日內T_ld<3': g.轉弱.mean(), 'T_ld中位': g.tld.median(), '價差中位%': g.sp.median()})
order = ['T_ld↑｜價差↑', 'T_ld↓｜價差↑', 'T_ld↑｜價差↓', 'T_ld↓｜價差↓']
RB = B_.groupby('象限').apply(aggB).reindex(order)
L_.append('\n# B. T_ld × 均線價差％ 10 日變化四象限（每月第一個交易日、T_ld ≥ 4 者）\n' + RB.to_markdown(floatfmt='.3f'))
# B2：只看 T_ld 6～9（停滯帶）
RB2 = B_[(B_.tld >= 6) & (B_.tld < 9)].groupby('象限').apply(aggB).reindex(order)
L_.append('\n## 只看 T_ld 6～9\n' + RB2.to_markdown(floatfmt='.3f'))
# B3：站上 6 後第 10 日的象限 × 結局
q10 = []
for t6, j, oc in zip(E.t6, E.j, E.結局):
    t = t6 + 10; q10.append(('T_ld↑' if dT[t, j] > 0 else 'T_ld↓') + ('｜價差↑' if dS[t, j] > 0 else '｜價差↓'))
E['象限10'] = q10
L_.append('\n## 站上 6 後第 10 日的象限 × 事後結局（列比例）\n' + pd.crosstab(E.象限10, E.結局, margins=True, normalize='index').reindex(order + ['All']).to_markdown(floatfmt='.2f'))
gq = ev(E.t6 + 10, E.j); gq['象限'] = E.象限10.to_numpy()
L_.append('\n## 站上 6 後第 10 日依象限進場（隔日開盤）\n' + gq.groupby('象限').apply(agg).reindex(order).to_markdown(floatfmt='.3f'))
txt = '\n'.join(L_); print(txt)
import os; os.makedirs('out_tld6', exist_ok=True); open('out_tld6/結果_確認.md', 'w').write(txt); E.to_pickle('/home/claude/tw-screener/lab/cache/tld_confirm_E.pkl')
# 圖
BLUE, ORANGE, GRAY, INK, INK2 = '#257de0', '#f47230', '#9c9c9c', '#222222', '#666666'
plt.rcParams.update({'font.sans-serif': ['Noto Sans CJK TC', 'DejaVu Sans'], 'axes.unicode_minus': False, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bbbbbb', 'xtick.color': INK2, 'ytick.color': INK2, 'font.size': 8.5, 'axes.titlesize': 10})
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
sel = ['① 站上 6 隔日買', '② 站上 6 後第 5 日 T_ld 仍較高', '② 站上 6 後第 10 日 T_ld 仍較高', '③ 同一輪首次站上 8 隔日買']; lab = ['① 站上 6', '② 第 5 日確認', '② 第 10 日確認', '③ 站上 8']
x = np.arange(4); a = ax[0]; w = .38
a.bar(x - w / 2, RA.loc[sel, '60日超額'] * 100, w, color=BLUE, label='進場後 60 日超額'); a.bar(x + w / 2, RA.loc[sel, '延後代價中位'] * 100, w, color=ORANGE, label='延後代價（中位，已漲 %）')
for xi, v in zip(x - w / 2, RA.loc[sel, '60日超額'] * 100): a.text(xi, v + .1, f'{v:+.2f}', ha='center', fontsize=7.5, color=INK)
for xi, v in zip(x + w / 2, RA.loc[sel, '延後代價中位'] * 100): a.text(xi, v + .1, f'{v:+.1f}', ha='center', fontsize=7.5, color=INK)
a.set_xticks(x, lab, fontsize=8); a.set_title('進場後 60 日超額 vs 延後代價（%）'); a.legend(frameon=False, fontsize=7.5); a.axhline(0, color=INK2, lw=.8)
a = ax[1]; a.plot(x, RA.loc[sel, '60日淨勝率'] * 100, '-o', color=BLUE, lw=2, label='60 日淨勝率'); a.plot(x, RA.loc[sel, '60日跌>20%'] * 100, '-o', color=ORANGE, lw=2, label='60 日跌 > 20%')
a.plot(x, RA.loc[sel, '抓到繼續漲比例'] * 100, '--o', color=GRAY, lw=1.6, label='抓到「繼續漲」比例')
for xi, v in zip(x, RA.loc[sel, '抓到繼續漲比例'] * 100): a.text(xi, v + 2, f'{v:.0f}', ha='center', fontsize=7.5, color=INK2)
a.set_xticks(x, lab, fontsize=8); a.set_title('勝率、左尾、涵蓋率（%）'); a.legend(frameon=False, fontsize=7.5); a.set_ylim(0, 110)
a = ax[2]; xq = np.arange(4); w = .38
a.bar(xq - w / 2, RB['60日超額'] * 100, w, color=BLUE, label='60 日超額'); a.bar(xq + w / 2, RB['60日內T_ld<3'] * 100 / 10, w, color=GRAY, label='60 日內 T_ld < 3 比例 ÷10')
for xi, v in zip(xq - w / 2, RB['60日超額'] * 100): a.text(xi, v + .05, f'{v:+.2f}', ha='center', fontsize=7.5, color=INK)
for xi, v in zip(xq + w / 2, RB['60日內T_ld<3'] * 100): a.text(xi, v / 10 + .05, f'{v:.0f}%', ha='center', fontsize=7.5, color=INK2)
a.set_xticks(xq, [o.replace('｜', '\n') for o in order], fontsize=8); a.set_title('B. T_ld ≥ 4：T_ld 與均線價差 10 日變化'); a.legend(frameon=False, fontsize=7.5); a.axhline(0, color=INK2, lw=.8)
fig.suptitle('T_ld 再確認：站上 6 後等確認、等到 8，以及 T_ld × 均線價差％｜奇數代碼', fontsize=11, x=0.01, ha='left', color=INK)
fig.text(0.01, 0.005, 'A：事件 2005-01～2024-05、隔日開盤進；延後代價＝從「站上 6 隔日開盤」到該規則進場價的漲幅。B：每月第一個交易日、T_ld ≥ 4 者；均線價差％＝(EMA12−EMA200)÷EMA200。', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 0.93)); fig.savefig('out_tld6/圖2_再確認.png', dpi=140)
