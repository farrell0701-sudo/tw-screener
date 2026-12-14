# 觀察（奇數）：階梯邊界的簡化／平滑版本比較與高原檢查
import sys, io, contextlib; sys.path.insert(0, '..')
import numpy as np, pandas as pd, wb, os
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); C = d.C; um = wb._mask(wb.universe(min_amt_q=0.2))
e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy()
SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan); AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
f60 = wb._fwd(60); b60 = np.nanmean(np.where(um, f60, np.nan), 1)
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); rows = []
for t in idx:
    js = np.nonzero((d.parity == 1) & um[t] & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(f60[t]))[0]
    sr = pd.Series(SP[t, js]).rank(pct=True).to_numpy(); ar = pd.Series(AP[t, js]).rank(pct=True).to_numpy()
    for n, j in enumerate(js): rows.append((t, j, SP[t, j], AP[t, j], sr[n], ar[n], f60[t, j] - b60[t], f60[t, j] - .0077))
D = pd.DataFrame(rows, columns=['t', 'j', 'sp', 'ap', 'spr', 'apr', 'x60', 'r60']); D['date'] = d.dates[D.t]; D['期'] = np.where(D.date < '2016-01-01', '2005–15', '2016–24')
si = np.digitize(D.sp, [-10, 0, 5, 10, 20, 30, 50]); ai = np.digitize(D.ap, [1.80, 2.50, 3.24, 4.26])
S0 = ((si == 4) & (ai <= 1)) | ((si == 5) & (ai == 1)) | ((si == 6) & ((ai == 1) | (ai == 2)))
cov0 = S0.mean(); ratio = D.sp / D.ap
D['score'] = D.spr - D.apr; D['score_rk'] = D.groupby('t').score.rank(pct=True)
defs = {'S0 現行階梯（5 格）': S0,
        'S1 矩形：價差 10～50%、ATR ≤ 3.24（V1–V3）': (D.sp >= 10) & (D.sp < 50) & (D.ap < 3.24),
        'S2 矩形：價差 10～50%、ATR ≤ 2.50（V1–V2）': (D.sp >= 10) & (D.sp < 50) & (D.ap < 2.50),
        'S3 價差÷ATR ≥ k（與 S0 同覆蓋率）': ratio >= ratio.quantile(1 - cov0),
        'S4 當日排名：價差百分位 − ATR 百分位 前 X%（同覆蓋率）': D.score_rk >= 1 - cov0,
        'S5 矩形＋排名：當日價差百分位 ≥ 0.7 且 ATR 百分位 ≤ 0.5': (D.spr >= .7) & (D.apr <= .5)}
rng = np.random.default_rng(1)
def evalf(m, nm):
    g, o = D[m], D[~m]; mo = D.assign(m=m).groupby(['t', 'm']).x60.mean().unstack(); dd = (mo[True] - mo[False]).dropna(); yr = d.dates[dd.index].year; ys = np.unique(yr)
    bs = [pd.concat([dd[yr == y] for y in rng.choice(ys, len(ys))]).mean() for _ in range(500)]
    return dict(定義=nm, 覆蓋率=m.mean(), 每月平均檔數=g.groupby('t').size().mean(), 空月比例=1 - g.t.nunique() / D.t.nunique(), 六十日超額=g.x60.mean(), 減其他=dd.mean(),
                下界=np.quantile(bs, .025), 左尾=(g.r60 <= -.2).mean(), 右尾=(g.r60 >= .3).mean(), 前期=g[g.期 == '2005–15'].x60.mean(), 後期=g[g.期 == '2016–24'].x60.mean(),
                平靜月=np.nan)
res = [evalf(m.to_numpy() if hasattr(m, 'to_numpy') else m, k) for k, m in defs.items()]
out = [f'# 階梯邊界的簡化／平滑版本（奇數、每月取樣 2005-01～2024-08；現行階梯覆蓋率 {cov0:.1%}）\n', pd.DataFrame(res).drop(columns='平靜月').to_markdown(index=False, floatfmt='.3f')]
# 高原：矩形四邊各移一段
grid = []
for lo in (5, 10, 15, 20):
    for hi in (30, 50, 80, 999):
        for amax in (2.5, 3.24, 4.26):
            m = (D.sp >= lo) & (D.sp < hi) & (D.ap < amax)
            if m.sum() < 500: continue
            g = D[m]; grid.append((lo, hi, amax, m.mean(), g.x60.mean(), (g.r60 <= -.2).mean(), g[g.期 == '2005–15'].x60.mean(), g[g.期 == '2016–24'].x60.mean()))
G = pd.DataFrame(grid, columns=['價差下限', '價差上限', 'ATR上限', '覆蓋率', '60日超額', '左尾', '2005–15', '2016–24'])
out.append('\n## 矩形高原檢查（價差下限 × 上限 × ATR 上限）\n' + G.to_markdown(index=False, floatfmt='.3f'))
txt = '\n'.join(out); print(txt); open('out_div/結果_階梯邊界.md', 'w').write(txt)
