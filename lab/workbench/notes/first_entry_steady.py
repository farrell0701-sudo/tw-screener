# 觀察（已結案方向，全部代碼 2005～2024-08）：第一次進入距高 5%～15% 且勻速的訊號品質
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
inb_prev = (dhp >= -0.15) & (dhp < -0.05)
r1 = g('ret', n=1); lim = np.where(d.dates < pd.Timestamp('2015-06-01'), 0.065, 0.095)[:, None]
live = np.zeros(T, bool); live[(d.dates >= '2005-01-01') & (d.dates <= '2024-08-15')] = True
ok = um & np.isfinite(d.C) & ~(r1 >= lim) & live[:, None]
H = 60; X = np.full((T, N), np.nan); X[:-(H + 1)] = d.Ofill[H + 1:]; net = np.clip(X / d.C - 1, -0.9, 3) - 0.0077
X20 = np.full((T, N), np.nan); X20[:-21] = d.Ofill[21:]; net20 = np.clip(X20 / d.C - 1, -0.9, 3) - 0.0077
rnd = np.nanmean(np.where(ok & np.isfinite(net), net, np.nan), axis=1); rnd20 = np.nanmean(np.where(ok & np.isfinite(net20), net20, np.nan), axis=1)
first = ok & band & ~inb_prev
groups = {'第一次進入＋勻速（無驚喜）': first & st & ~sur, '　└ 勻速：從上面掉進來': first & st & ~sur & (dhp >= -0.05), '　└ 勻速：從下面漲上來': first & st & ~sur & (dhp < -0.15),
          '第一次進入、非勻速': first & ~st, '　└ 非勻速：從上面掉進來': first & ~st & (dhp >= -0.05), '　└ 非勻速：從下面漲上來': first & ~st & (dhp < -0.15),
          '已在區間內＋勻速（M-473 主體）': ok & band & inb_prev & st & ~sur}
rows = []
for k, (nm, m) in enumerate(groups.items()):
    ii, jj = np.nonzero(m & np.isfinite(net)); v = net[ii, jj]; v20 = net20[ii, jj]
    ex = v - rnd[ii]; ex20 = v20 - rnd20[ii]; mon = pd.Series(ex).groupby(d.dates[ii].to_period('M')).mean()
    tt = mon.mean() / (mon.std() / np.sqrt(len(mon)))
    yrs = pd.Series(ex).groupby(d.dates[ii].year).mean()
    rows.append((nm, len(v), f'{np.nanmean(v20):+.2%}', f'{np.nanmean(ex20):+.2%}', f'{np.nanmean(v):+.2%}', f'{np.nanmedian(v):+.2%}', f'{np.mean(v > 0):.0%}', f'{np.nanmean(ex):+.2%}', f'{tt:.1f}',
                 f'{np.mean(v <= -0.2):.1%}', f'{np.mean(v >= 0.3):.1%}', f'{(yrs > 0).sum()}／{len(yrs)}',
                 f'{np.nanmean(ex[d.dates[ii] <= "2015-12-31"]):+.2%}', f'{np.nanmean(ex[d.dates[ii] >= "2016-01-01"]):+.2%}'))
R = pd.DataFrame(rows, columns=['組', '筆數(無冷卻)', '20日淨', '20日−隨機', '60日淨', '60日中位', '勝率', '60日−隨機', '月t', '跌>20%', '漲>30%', '正年份', '2005–15', '2016–24'])
print(R.to_markdown(index=False))
