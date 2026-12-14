# 觀察（奇數）：T2 實際進場 × 替代出場（單筆，不含組合名額效應）
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab'); sys.path.insert(0, '..')
for p in ('kit', 'core', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd, wb, os
from data import Base
import engine
from rank import RankSim
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); um = wb._mask(wb.universe(min_amt_q=0.2))
B = Base(); S = RankSim(engine.load_spec('x1'), B)
Ov, CA, VALID, ATRP, LD = S.Ov, S.CA, S.VALID, S.ATRP, S.LD
FEE, TAX, SLIP = .00085, .003, .0015; T = len(B.dates)
R = pd.read_pickle(LAB / 'cache/strat_coords.pkl'); R = R[R.策略 == 'T2'].copy()
R4 = np.asarray(wb.f('rev_high', m=3, lookback=24).a, np.float64)
rk = {t: pd.Series(R4[t, np.nonzero(um[t])[0]], index=np.nonzero(um[t])[0]).rank(pct=True) for t in R.t.unique()}
R['R4pct'] = [rk[t].get(j, np.nan) for t, j in zip(R.t, R.j)]
V = {'E0 原版': dict(k=4, lo=.04, hi=.15, be=.06, bemode='fix', maxh=250),
     'E1 拿掉保本': dict(k=4, lo=.04, hi=.15, be=None, maxh=250),
     'E2 保本門檻＝2×ATR（≥6%）': dict(k=4, lo=.04, hi=.15, be=2, bemode='atr', maxh=250),
     'E3 停損上限 25%': dict(k=4, lo=.04, hi=.25, be=.06, bemode='fix', maxh=250),
     'E4 拿掉保本＋上限 25%': dict(k=4, lo=.04, hi=.25, be=None, maxh=250),
     'E5 固定 60 日': dict(k=None, be=None, maxh=60),
     'E6 固定 120 日': dict(k=None, be=None, maxh=120)}
def sim(t0, j, v):
    if t0 >= T or not VALID[t0, j] or not Ov[t0, j] > 0: return np.nan, np.nan
    px = Ov[t0, j] * (1 + SLIP); hi = px; a = ATRP[t0 - 1, j]
    dd = None
    if v['k']: dd = v['lo'] if not np.isfinite(a) else min(max(a * v['k'], v['lo']), v['hi'])
    trig = None
    if v['be'] is not None: trig = v['be'] if v['bemode'] == 'fix' else max(.06, v['be'] * (a if np.isfinite(a) else .02))
    sig = False
    for t in range(t0, T):
        if sig:
            if VALID[t, j] and not LD[t, j] and Ov[t, j] > 0:
                out = Ov[t, j] * (1 - SLIP); return out * (1 - FEE - TAX) * (1 - FEE) / px - 1 if False else (out * (1 - FEE - TAX)) / (px / (1 - FEE)) - 1, t - t0
            continue
        held = t - t0 + 1
        if held >= v['maxh']: sig = True; continue
        if not VALID[t, j]: continue
        cc = CA[t, j]
        if not np.isfinite(cc): continue
        hi = max(hi, cc)
        if dd is not None and cc < hi * (1 - dd): sig = True
        elif trig is not None and hi >= px * (1 + trig) and cc < px * 1.005: sig = True
    return np.nan, np.nan
res = []
for _, r in R.iterrows():
    t0 = int(r.t) + 1; row = dict(t=r.t, j=r.j, 實際=r.報酬, 位置=r.位置, ai=r.ai, R4pct=r.R4pct, 期=r.期)
    for nm, v in V.items(): row[nm], row[nm + '_天'] = sim(t0, int(r.j), v)
    res.append(row)
X = pd.DataFrame(res)
chk = X[['實際', 'E0 原版']].dropna(); diffp = (chk['實際'] - chk['E0 原版']).abs()
out = [f'# T2 替代出場（奇數、T2 實際進場 {len(X)} 筆、單筆模擬不含名額效應）\n', f'重現檢查：E0 與實際報酬相差 < 0.5% 的比例 {(diffp < .005).mean():.0%}、相關 {chk.corr().iloc[0, 1]:.3f}、平均 E0 {chk["E0 原版"].mean():+.2%} vs 實際 {chk["實際"].mean():+.2%}（差異來自下市／停牌與期末未平倉處理）\n']
X['區'] = np.select([X.位置 == '階梯', X.位置 == '降權點', X.ai >= 3], ['階梯', '降權點', '高波動 V4–V5'], '其他（低中波動）')
X['高波動×營收'] = np.where((X.ai >= 3) & (X.R4pct >= .8), '高波動×營收前20%', np.where(X.ai >= 3, '高波動×其他', ''))
def agg(g):
    o = {}
    for nm in V:
        r = g[nm].dropna(); h = g[nm + '_天'].dropna()
        o[nm] = f'{r.mean():+.1%}｜{(r > 0).mean():.0%}｜{(r <= -.1).mean():.0%}｜{h.mean():.0f}日｜{r.mean() / max(h.mean(), 1) * 1e4:.1f}bp'
    return pd.Series(o)
out.append('格式：每筆平均｜勝率｜≤−10% 比例｜平均持有｜每日效率（每筆平均 ÷ 平均持有天數）\n')
out.append('## 全體\n' + agg(X).to_frame('全體').to_markdown())
out.append('\n## 依區域\n' + X.groupby('區').apply(agg).T.to_markdown())
out.append('\n## 高波動 × 營收\n' + X[X['高波動×營收'] != ''].groupby('高波動×營收').apply(agg).T.to_markdown())
out.append('\n## 兩期（每筆平均）\n' + X.groupby(['區', '期'])[list(V)].mean().to_markdown(floatfmt='+.3f'))
txt = '\n'.join(out); print(txt); os.makedirs('out_t2_exit', exist_ok=True); open('out_t2_exit/結果.md', 'w').write(txt); X.to_pickle(LAB / 'cache/t2_exit_alt.pkl')
