# M-473 後續描述（全部代碼 2005～2024-11；已結案方向的觀察，不據以改規則）
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); T, N = d.T, d.N; U = wb.universe(min_amt_q=0.2, parity='all'); um = wb._mask(U)
g = lambda *a, **k: np.asarray(wb.f(*a, **k).a, np.float64)
r2, up, pb = g('trend_r2', n=20), g('up_days', n=10), g('pullback', n=20, k=10)
st = np.zeros((T, N), bool); st[1:] = (r2[:-1] >= 0.8) & (up[:-1] >= 6) & (pb[:-1] >= -0.06)
sur = (g('ret_z', n=20) >= 2.5) & (g('vol_ratio', short=1, long=20) >= 2)
dh = g('dist_high', n=250); band = (dh >= -0.15) & (dh < -0.05); dhp = np.full((T, N), np.nan); dhp[1:] = dh[:-1]
r1 = g('ret', n=1); lim = np.where(d.dates < pd.Timestamp('2015-06-01'), 0.065, 0.095)[:, None]
live = np.zeros(T, bool); live[(d.dates >= '2005-01-01') & (d.dates <= '2024-08-15')] = True
ok = um & np.isfinite(d.C) & ~(r1 >= lim) & live[:, None]
# 1. 第一次進入距高 5%～15%
first = ok & band & ~((dhp >= -0.15) & (dhp < -0.05))
fa = first & (dhp >= -0.05); fb = first & (dhp < -0.15)
#print('＞1 第一次進入區間（前一日不在區間）：', f'{first.sum():,} 次；從上面掉進來 {fa.sum() / first.sum():.0%}、從下面漲上來 {fb.sum() / first.sum():.0%}')
#print('＞1 其中符合勻速（前一日）：', f'從上面掉進來 {(fa & st).sum() / fa.sum():.1%}、從下面漲上來 {(fb & st).sum() / fb.sum():.1%}、整體 {(first & st).sum() / first.sum():.1%}')
sig = ok & band & st & ~sur
#print('＞1 訊號中：前一日距高 ≤ 5%（回檔掉進來）', f'{np.mean(dhp[sig] >= -0.05):.0%}、前一日已在區間 {np.mean((dhp[sig] >= -0.15) & (dhp[sig] < -0.05)):.0%}、從 15% 外漲上來 {np.mean(dhp[sig] < -0.15):.0%}；訊號日漲跌中位 {np.nanmedian(r1[sig]):+.2%}、下跌比例 {np.mean(r1[sig] < 0):.0%}')
# 2. 負報酬訊號特徵（冷卻 20 日）
H = 60; X = np.full((T, N), np.nan); X[:-(H + 1)] = d.Ofill[H + 1:]; net = np.clip(X / d.C - 1, -0.9, 3) - 0.0077
mn = np.full((T, N), np.nan)
ev = []; last = np.full(N, -10 ** 9)
for t in range(T):
    js = np.nonzero(sig[t])[0]
    for j in js[t - last[js] > 20]:
        if np.isfinite(net[t, j]): ev.append((t, j)); last[j] = t
t_, j_ = np.array(ev).T
F = {'訊號日漲跌': r1, '前一日距高': dhp, '距 250 日低點漲幅': g('dist_low', n=250), '高於 50 日線': g('ma_dist', n=50), '高於 20 日線': g('ma_dist', n=20),
     'ATR%（波動）': g('atrp'), '近 20 日漲幅': g('ret', n=20), '近 60 日漲幅': g('ret', n=60), '量比 5/60': g('vol_ratio'), '布林寬度': g('bb_width'),
     '直線度 R²(20)': r2, '最深回檔(20)': pb, 'T_ld': g('tld'), '營收 3 月 vs 24 月高': g('rev_high', m=3, lookback=24), '營收年增(3)': g('rev_yoy', m=3),
     '20 日成交額（億）': g('amt') / 1e8}
E = pd.DataFrame({k: v[t_, j_] for k, v in F.items()}); E['net'] = net[t_, j_]
E['大盤 200 日線上'] = np.asarray(wb.f('mkt_above_ma', n=200).a, float)[t_]; E['多空點之上'] = np.asarray(wb.f('mkt_bull').a, float)[t_]
E['上櫃'] = (d.mkt[j_] == 'tpex').astype(float)
# 持有期路徑：最大不利、何時見底
mae = np.array([np.nanmin(d.Cff[t + 1:t + 61, j]) / d.C[t, j] - 1 for t, j in zip(t_, j_)])
mfe = np.array([np.nanmax(d.Cff[t + 1:t + 61, j]) / d.C[t, j] - 1 for t, j in zip(t_, j_)])
r5 = np.array([d.Cff[t + 5, j] / d.C[t, j] - 1 for t, j in zip(t_, j_)]); r20 = np.array([d.Cff[t + 20, j] / d.C[t, j] - 1 for t, j in zip(t_, j_)])
E['持有中最大不利'] = mae; E['持有中最大有利'] = mfe; E['5 日後'] = r5; E['20 日後'] = r20
neg, pos, bad = E.net < 0, E.net > 0, E.net <= -0.2
print(f'＞2 事件 {len(E):,}：負報酬 {neg.mean():.0%}、跌超過 20% {bad.mean():.1%}')
rows = []
for c in [c for c in E.columns if c != 'net']:
    v = E[c]; a, b, cbad = v[pos].median(), v[neg].median(), v[bad].median()
    from scipy.stats import mannwhitneyu
    try: auc = mannwhitneyu(v[neg].dropna(), v[pos].dropna()).statistic / (v[neg].notna().sum() * v[pos].notna().sum())
    except Exception: auc = np.nan
    rows.append((c, a, b, cbad, auc, v.notna().mean()))
R = pd.DataFrame(rows, columns=['特徵', '正報酬中位', '負報酬中位', '跌>20%中位', 'AUC(負>正)', '覆蓋']).set_index('特徵')
R['偏離'] = (R['AUC(負>正)'] - 0.5).abs(); R = R.sort_values('偏離', ascending=False)
pd.set_option('display.width', 200); print('＞2\n' + R.round(3).to_string())
E.to_pickle('/tmp/m473_ev.pkl')
