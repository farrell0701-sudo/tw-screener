# 觀察 O-090（收盤在當日區間位置 20 日平均 CLV20）、O-091（成交額趨勢 AMT20/AMT120）：階梯內能否區分訊號品質與獲利結構；控制位置（距 50 日高、20 日漲幅）
import sys, io, contextlib
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
sys.path.insert(0, str(LAB / 'workbench'))
import numpy as np, pandas as pd
from data import Base
import wb
from M469 import adj_ohlc
wb.plt = None
with contextlib.redirect_stdout(io.StringIO()): wb.init()
d = wb._d(); B = Base(); assert list(B.keys) == list(d.keys)
O, H, L, C, tr, atr, V = adj_ohlc(B)
um = wb._mask(wb.universe(min_amt_q=0.2))
Cc = d.C; e12 = pd.DataFrame(Cc).ewm(span=12, adjust=False).mean().to_numpy(); e200 = pd.DataFrame(Cc).ewm(span=200, adjust=False).mean().to_numpy()
cnt = pd.DataFrame(Cc).expanding().count().to_numpy(); SP = np.where(cnt >= 200, (e12 - e200) / e200 * 100, np.nan)
AP = np.asarray(wb.f('atrp', n=20).a, np.float64) * 100
SI = np.digitize(np.nan_to_num(SP, nan=-99), [-10, 0, 5, 10, 20, 30, 50]); AI = np.digitize(np.nan_to_num(AP, nan=99), [1.80, 2.50, 3.24, 4.26])
STAIR = np.zeros_like(SI, bool)
for a, b in {(4, 0), (4, 1), (5, 1), (6, 1), (6, 2)}: STAIR |= (SI == a) & (AI == b)
STAIR &= np.isfinite(SP) & np.isfinite(AP)
HIV = np.isfinite(SP) & (SP >= 10) & (AI >= 3)
rng_ = H - L; clv = np.where(rng_ > 0, (C - L) / rng_, np.nan)
CLV20 = pd.DataFrame(clv).rolling(20, min_periods=15).mean().to_numpy()
AM = d.AMT.astype(np.float64)
a20 = pd.DataFrame(AM).rolling(20, min_periods=15).mean(); a60 = pd.DataFrame(AM).rolling(60, min_periods=45).mean(); a120 = pd.DataFrame(AM).rolling(120, min_periods=90).mean()
AT = np.log(a20 / a120).to_numpy(); AT60 = np.log(a20 / a60).to_numpy()
Cf = pd.DataFrame(Cc).ffill().to_numpy(); mx50 = pd.DataFrame(Cf).rolling(50, min_periods=40).max().to_numpy(); DH = Cf / mx50 - 1
R20 = Cf / np.vstack([np.full((20, Cf.shape[1]), np.nan), Cf[:-20]]) - 1
F50 = wb._fwd(50); Bm = np.nanmean(np.where(um, F50, np.nan), 1)
idx = wb._sample_idx('2005-01-01', '2024-08-31', 'M'); rows = []
for t in idx:
    js = np.nonzero((d.parity == 1) & um[t] & np.isfinite(SP[t]) & np.isfinite(AP[t]) & np.isfinite(F50[t]))[0]
    for j in js:
        rows.append((t, j, STAIR[t, j], HIV[t, j], CLV20[t, j], AT[t, j], AT60[t, j], DH[t, j], R20[t, j], AP[t, j], SP[t, j], F50[t, j] - Bm[t], F50[t, j] - .0077))
D = pd.DataFrame(rows, columns=['t', 'j', 'stair', 'hiv', 'clv', 'at', 'at60', 'dh', 'r20', 'ap', 'sp', 'x50', 'r50'])
D['date'] = d.dates[D.t]; D['yr'] = D.date.dt.year; D['期'] = np.where(D.yr <= 2015, '2005–15', '2016–24')
D['ltail'] = (D.r50 <= -.2).astype(float); D['rtail'] = (D.r50 >= .3).astype(float)
rng = np.random.default_rng(7)
def boot(g, col):
    ys = g.yr.unique(); by = {y: g[g.yr == y] for y in ys}
    def df(x): return x[x[col] == 'Q5'].x50.mean() - x[x[col] == 'Q1'].x50.mean()
    bs = [df(pd.concat([by[y] for y in rng.choice(ys, len(ys))])) for _ in range(300)]
    return np.nanquantile(bs, .025), np.nanquantile(bs, .975)
def qtab(S, feat, nm):
    S = S.dropna(subset=[feat]).copy(); S['q'] = pd.qcut(S[feat].rank(method='first'), 5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])
    t = S.groupby('q', observed=True).agg(切點中位=(feat, 'median'), 筆數=('x50', 'size'), 超額50=('x50', 'mean'), 中位淨=('r50', 'median'), 左尾=('ltail', 'mean'), 右尾=('rtail', 'mean'),
                                         距50高=('dh', 'median'), 漲20=('r20', 'median'), ATR=('ap', 'median'))
    lo, hi = boot(S, 'q'); dif = t.loc['Q5', '超額50'] - t.loc['Q1', '超額50']
    p = {per: S[(S.期 == per) & (S.q == 'Q5')].x50.mean() - S[(S.期 == per) & (S.q == 'Q1')].x50.mean() for per in ('2005–15', '2016–24')}
    return f'\n### {nm}\n' + t.to_markdown(floatfmt='.3f') + f'\n\nQ5 − Q1：{dif:+.2%}（年區塊 95% {lo:+.2%}～{hi:+.2%}）；2005–15 {p["2005–15"]:+.2%}、2016–24 {p["2016–24"]:+.2%}；左尾 Q5−Q1 {t.loc["Q5", "左尾"] - t.loc["Q1", "左尾"]:+.1%}、右尾 {t.loc["Q5", "右尾"] - t.loc["Q1", "右尾"]:+.1%}', dif, S
out = [f'# O-090／O-091 階梯內第三維度：CLV20（收盤在當日區間位置 20 日平均）與成交額趨勢（ln AMT20/AMT120）（奇數、每月取樣 2005-01～2024-08、50 日口徑、開盤進出；左尾 ≤−20%、右尾 ≥+30%）\n']
St = D[D.stair]; out.append(f'階梯 {len(St):,} 筆（超額 {St.x50.mean():+.2%}、左尾 {St.ltail.mean():.1%}、右尾 {St.rtail.mean():.1%}）；高波動價差≥10%（V4–V5）{D.hiv.sum():,} 筆；全體 {len(D):,} 筆')
out.append('\n特徵相關（階梯內 Spearman）：\n' + St[['clv', 'at', 'at60', 'dh', 'r20', 'ap', 'sp']].corr(method='spearman').to_markdown(floatfmt='.2f'))
for feat, nm in (('clv', 'O-090 CLV20'), ('at', 'O-091 成交額趨勢 AMT20/AMT120'), ('at60', 'O-091b 成交額趨勢 AMT20/AMT60')):
    out.append(f'\n## {nm}')
    for sub, snm in ((D[D.stair], '階梯內'), (D[D.hiv], '高波動 價差≥10%（對照）'), (D[~D.stair & ~D.hiv], '其他（對照）')):
        s, dif, S = qtab(sub, feat, snm); out.append(s)
    # 控制位置：階梯內 距 50 日高 三分位 × 特徵五分位
    S = D[D.stair].dropna(subset=[feat, 'dh', 'r20']).copy()
    for ctl, cnm in (('dh', '距 50 日高'), ('r20', '20 日漲幅')):
        S['c'] = pd.qcut(S[ctl].rank(method='first'), 3, labels=['低', '中', '高'])
        rr = []
        for c, g in S.groupby('c', observed=True):
            g = g.copy(); g['q'] = pd.qcut(g[feat].rank(method='first'), 5, labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5'])
            a, b = g[g.q == 'Q5'], g[g.q == 'Q1']
            rr.append(dict(控制組=f'{cnm} {c}', 筆數=len(g), Q1超額=b.x50.mean(), Q5超額=a.x50.mean(), 差=a.x50.mean() - b.x50.mean(), Q1左尾=b.ltail.mean(), Q5左尾=a.ltail.mean(), Q1右尾=b.rtail.mean(), Q5右尾=a.rtail.mean()))
        out.append(f'\n### 階梯內控制 {cnm}（三分位內再分特徵五分位）\n' + pd.DataFrame(rr).to_markdown(index=False, floatfmt='.3f'))
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_階梯CLV成交額.md', 'w').write(txt); D.to_pickle(LAB / 'cache/stair_clv_amt.pkl')
