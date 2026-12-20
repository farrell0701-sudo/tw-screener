# 觀察 O-094：X1 主候選健康檢查門檻（故障地圖框架 ②）——回測滾動報酬分布、誤報頻率、偵測延遲（alpha 歸零的模擬失效版）、目前位置
import sys
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd
from data import Base
import engine, full, evalu as E
B = Base(); d = pd.DatetimeIndex(B.dates); END = '2026-11-13'; RES = '2024-12-31'; NP = 100
xs = full.FullSim(engine.load_spec('x_dh5'), B); PX = [xs.path(p, 1000, end=END)[0] for p in range(NP)]
X = E.path_mean(PX).loc['2005-01-03':END]
tr = B.P['index']['TAIEX_TR'].reindex(d).ffill().pct_change().reindex(X.index).fillna(0)
ex = X - tr                                                   # 每日超額（相對報酬指數）
out = ['# O-094 X1 主候選健康檢查門檻（100 路徑平均日報酬；分布只用研究期 2005-01～2024-12-31；之後只標位置）\n']
# 每月檢查點：每月最後一個交易日
me = X.groupby(X.index.to_period('M')).apply(lambda s: s.index[-1]).values
def roll(r, n): return (1 + r).rolling(n).apply(np.prod, raw=True) - 1
H = {'6 個月 絕對': (X, 126), '6 個月 超額（相對報酬指數）': (ex, 126), '12 個月 超額': (ex, 252)}
rows = []; S = {}
for nm, (r, n) in H.items():
    rr = roll(r, n); S[nm] = rr; ref = rr.loc[:RES].loc[me[me <= pd.Timestamp(RES)]].dropna()
    q = ref.quantile([.01, .05, .10, .25, .5]); now = rr.loc[:END].iloc[-1]
    rows.append({'指標': nm, '1%': q[.01], '5%': q[.05], '10%': q[.10], '25%': q[.25], '中位': q[.5], '目前（2026-11-13）': now, '目前百分位': (ref < now).mean()})
out.append('## 1. 回測分布（每月月底取樣、研究期）與目前位置\n' + pd.DataFrame(rows).set_index('指標').to_markdown(floatfmt='+.3f'))
# 2. 規則：月底檢查，低於研究期第 p 百分位連續 N 次 → 觸發。誤報＝研究期內觸發次數（每次觸發後冷卻 6 個月）
def fire(rr, thr, N, dates):
    v = rr.loc[dates].to_numpy(); c = 0; hits = []; cool = -1
    for i, x in enumerate(v):
        c = c + 1 if (np.isfinite(x) and x < thr) else 0
        if c >= N and i > cool: hits.append(dates[i]); cool = i + 6; c = 0
    return hits
mr = [t for t in me if t <= pd.Timestamp(RES)]
out.append('\n## 2. 研究期（2005～2024，20 年）的觸發次數（＝在一個仍然有效的策略上誤報）')
rr_ = []
for nm, (r, n) in H.items():
    rr = S[nm]; ref = rr.loc[mr].dropna()
    for p in (.05, .10):
        thr = ref.quantile(p)
        for N in (1, 2, 3):
            h = fire(rr, thr, N, mr)
            # 觸發後 6 個月 X1 報酬與超額（若照原樣續抱）
            aft = [((1 + X.loc[t:].iloc[1:127]).prod() - 1, (1 + ex.loc[t:].iloc[1:127]).prod() - 1) for t in h]
            rr_.append({'指標': nm, '門檻': f'第 {p:.0%} 百分位（{thr:+.1%}）', '連續次數': N, '觸發次數': len(h), '觸發月': '、'.join(str(t)[:7] for t in h),
                        '觸發後 6 月報酬 平均': np.mean([a for a, b in aft]) if aft else np.nan, '觸發後 6 月超額 平均': np.mean([b for a, b in aft]) if aft else np.nan})
out.append(pd.DataFrame(rr_).to_markdown(index=False, floatfmt='+.3f'))
# 3. 偵測力：失效模擬＝從某日起超額的平均歸零（同樣雜訊）。從 200 個隨機起點，量觸發延遲
rng = np.random.default_rng(3); alpha = ex.loc[:RES].mean()
out.append(f'\n## 3. 偵測延遲（模擬失效：從隨機起點開始，每日超額扣掉研究期平均 {alpha * 252:+.1%}／年＝alpha 歸零；200 次；24 個月內沒觸發記為未偵測）')
rr3 = []
starts = rng.choice(np.arange(300, len(X.loc[:RES]) - 520), 200)
for nm, (r, n) in H.items():
    if '絕對' in nm: continue
    ref = S[nm].loc[mr].dropna()
    for p in (.05, .10):
        thr = ref.quantile(p)
        for N in (1, 2, 3):
            lags = []
            for s0 in starts:
                r2 = ex.copy(); r2.iloc[s0:] = r2.iloc[s0:] - alpha; rr = roll(r2, n)
                dts = [t for t in mr if t > X.index[s0]][:24]; h = fire(rr, thr, N, dts)
                lags.append((X.index.get_loc(h[0]) - s0) / 21 if h else np.nan)
            lags = np.array(lags)
            rr3.append({'指標': nm, '門檻': f'{p:.0%}', '連續次數': N, '24 月內偵測率': np.isfinite(lags).mean(), '延遲中位（月）': np.nanmedian(lags)})
out.append(pd.DataFrame(rr3).to_markdown(index=False, floatfmt='.2f'))
# 4. 目前（2026 年）月底路徑
cur = pd.DataFrame({nm: S[nm].loc[[t for t in me if t >= pd.Timestamp('2025-06-01')]] for nm in H})
out.append('\n## 4. 近期月底數值（2025-06 起）\n' + cur.to_markdown(floatfmt='+.3f'))
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_X1健康檢查.md', 'w').write(txt)
