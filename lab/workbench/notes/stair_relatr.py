# 觀察 O-096：O-057「大盤高波動時階梯失效」是否是固定 ATR% 切點造成——改用當日股池 ATR% 相對排名（20／40／60／80 百分位）分格重做
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
import wb
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); um = wb._mask(wb.universe(min_amt_q=0.2)); dates = pd.DatetimeIndex(d.dates)
C = d.C; e12 = pd.DataFrame(C).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(C).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(C).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
CELLS = {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}
SI = np.digitize(np.nan_to_num(SP, nan=-99), [-10, 0, 5, 10, 20, 30, 50])
tx = pd.Series(d.taiex_tr, index=dates); mvol = (tx.pct_change().rolling(20).std() * np.sqrt(252)).to_numpy()
MINN = int(sys.argv[1]) if len(sys.argv) > 1 else 5
F = {h: wb._fwd(h) for h in (50, 60)}
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M')
rows = []
for t in idx:
    m = (d.parity == 1) & um[t] & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(F[60][t])
    if m.sum() < 50: continue
    a = AP[t]; fix = np.digitize(a, [1.80, 2.50, 3.24, 4.26])
    q = np.nanquantile(a[m], [.2, .4, .6, .8]); rel = np.digitize(a, q)
    sf = np.zeros(len(a), bool); sr = np.zeros(len(a), bool)
    for x, y in CELLS: sf |= (SI[t] == x) & (fix == y); sr |= (SI[t] == x) & (rel == y)
    rec = dict(t=t, date=dates[t], mvol=mvol[t], q20=q[0], q80=q[3], n=m.sum())
    for h in (50, 60):
        b = np.nanmean(F[h][t][m])
        for nm, s in (('固定', sf), ('相對', sr)):
            si = s & m; ot = ~s & m
            rec[f'{nm}_{h}_差'] = np.nanmean(F[h][t][si]) - np.nanmean(F[h][t][ot]) if si.sum() >= MINN else np.nan
            rec[f'{nm}_{h}_超額'] = np.nanmean(F[h][t][si]) - b if si.sum() >= MINN else np.nan
            rec[f'{nm}_{h}_左尾'] = np.mean(F[h][t][si] <= -.2) if si.sum() >= MINN else np.nan
            rec[f'{nm}_數'] = int(si.sum())
    rec['只在固定'] = int((sf & ~sr & m).sum()); rec['只在相對'] = int((sr & ~sf & m).sum())
    rows.append(rec)
D = pd.DataFrame(rows); D['大盤波動'] = pd.qcut(D.mvol, 3, labels=['低', '中', '高'])
print("COUNT", D.groupby("大盤波動", observed=True).apply(lambda x: pd.Series({"固定<5": (x["固定_數"] < 5).mean(), "固定=0": (x["固定_數"] == 0).mean(), "相對<5": (x["相對_數"] < 5).mean()})).to_string())
D['期'] = np.where(D.date.dt.year <= 2015, '2005–15', '2016–24')
MINN0=0
rng = np.random.default_rng(5)
def ci(s, yrs):
    g = pd.DataFrame({'s': s, 'y': yrs}).dropna(); ys = g.y.unique()
    bs = [pd.concat([g[g.y == y] for y in rng.choice(ys, len(ys))]).s.mean() for _ in range(400)]
    return np.quantile(bs, [.025, .975])
out = [f'# O-096 O-057 重做：固定 ATR% 切點 vs 當日股池 ATR% 相對排名（奇數、每月第一個交易日、2005-01～2024-08、隔日開盤；差＝階梯 − 其他）\n']
tb = D.groupby('大盤波動', observed=True).agg(月數=('t', 'size'), 大盤年化波動=('mvol', 'median'), ATR20分位=('q20', 'median'), ATR80分位=('q80', 'median'),
                                          固定_階梯檔數=('固定_數', 'median'), 相對_階梯檔數=('相對_數', 'median'), 只在固定=('只在固定', 'median'), 只在相對=('只在相對', 'median'))
out.append('## 1. 各大盤波動三分位的分格狀況（每月中位）\n' + tb.to_markdown(floatfmt='.2f'))
out.append('\n## 2. 階梯 − 其他（每月平均；括號＝年區塊 95% 區間）')
r = []
for h in (60, 50):
    for nm in ('固定', '相對'):
        row = {'口徑': f'{nm}切點・{h} 日'}
        for g, X in D.groupby('大盤波動', observed=True):
            lo, hi = ci(X[f'{nm}_{h}_差'], X.date.dt.year); row[f'大盤波動{g}'] = f'{X[f"{nm}_{h}_差"].mean():+.2%}（{lo:+.1%}～{hi:+.1%}）'
        row['全部'] = f'{D[f"{nm}_{h}_差"].mean():+.2%}'
        row['高−低'] = f'{D[D.大盤波動 == "高"][f"{nm}_{h}_差"].mean() - D[D.大盤波動 == "低"][f"{nm}_{h}_差"].mean():+.2%}'
        r.append(row)
out.append(pd.DataFrame(r).to_markdown(index=False))
out.append('\n## 3. 50 日：階梯超額（減股池）與左尾，依大盤波動')
r = []
for nm in ('固定', '相對'):
    for g, X in D.groupby('大盤波動', observed=True):
        r.append({'切點': nm, '大盤波動': g, '階梯超額': X[f'{nm}_50_超額'].mean(), '階梯左尾': X[f'{nm}_50_左尾'].mean(), '階梯檔數中位': X[f'{nm}_數'].median()})
out.append(pd.DataFrame(r).to_markdown(index=False, floatfmt='.3f'))
out.append('\n## 4. 兩期（60 日差，依大盤波動）\n' + D.groupby(['期', '大盤波動'], observed=True)[['固定_60_差', '相對_60_差']].mean().unstack().to_markdown(floatfmt='+.3f'))
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_階梯相對ATR.md', 'w').write(txt)
