# 觀察 O-092：壞日子的相關性（故障地圖框架：備援要「各自獨立壞掉」才有效）——X1 主候選、T2、T1、定版合併
import sys
from pathlib import Path
LAB = Path('/home/claude/tw-screener/lab')
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
import numpy as np, pandas as pd
from data import Base
import engine, full, evalu as E
from rank import RankSim, mix_series
from L155 import bull_line
B = Base(); d = pd.DatetimeIndex(B.dates); END = '2026-11-13'; NP = 20
s1 = RankSim(engine.load_spec('v41'), B); s2 = RankSim(engine.load_spec('x1'), B)
P1 = [s1.path(p) for p in range(NP)]; P2 = [s2.path(p) for p in range(NP)]
T1 = E.path_mean([x[0] for x in P1]); T2 = E.path_mean([x[0] for x in P2])
CB = E.path_mean([mix_series([P2[i][0], P1[i][0]], [0.6, 0.4]) for i in range(NP)])
xs = full.FullSim(engine.load_spec('x_dh5'), B); X1 = E.path_mean([xs.path(p, 1000, end=END)[0] for p in range(NP)])
tr = B.P['index']['TAIEX_TR'].reindex(d).ffill(); px = B.P['index']['TAIEX_P'].reindex(d).ffill(); M = tr.pct_change()
R = pd.DataFrame({'X1': X1, 'T2': T2, 'T1': T1, '定版': CB, '大盤': M}).loc['2005-01-03':END].dropna()
bear = pd.Series(bull_line(px.to_numpy(), d), index=d).shift(1).reindex(R.index).fillna(False)
b200 = (tr < tr.rolling(200).mean()).shift(1).reindex(R.index).fillna(False)
PER = {'全期 2005～2026-11': (None, None), '2005–15': ('2005', '2015'), '2016～2024-11': ('2016', '2024-11-24'), '2024-11-25～2026-11': ('2024-11-25', END)}
PAIRS = [('X1', 'T2'), ('X1', 'T1'), ('T2', 'T1'), ('X1', '定版')]
out = ['# O-092 壞日子的相關性（X1 主候選、T2、T1、定版合併；各 20 路徑平均日報酬；全部代碼、組合層）\n',
       '注意：只挑壞日子算相關會有「截斷偏誤」（條件縮小了波動範圍，相關自然變低），所以另報「一起虧的機率 vs 若獨立時的機率」與尾端同時發生的倍數，這兩項不受截斷影響。\n']
def block(X, nm):
    rows = []
    A = X.大盤 <= -0.02; Bb = bear.reindex(X.index); C2 = b200.reindex(X.index)
    for a, b in PAIRS:
        x, y = X[a], X[b]
        def cc(m): return x[m].corr(y[m]) if m.sum() > 20 else np.nan
        pa, pb = (x[A] < 0).mean(), (y[A] < 0).mean(); pab = ((x[A] < 0) & (y[A] < 0)).mean()
        qa, qb = x.quantile(.05), y.quantile(.05); wa, wb = x <= qa, y <= qb
        rows.append({'組合': f'{a} × {b}', '全部日相關': x.corr(y), '大盤跌>2% 日相關': cc(A), '多空點空方 相關': cc(Bb), '200日線下 相關': cc(C2), '多頭日相關': cc(~Bb),
                     '大盤跌>2% 天數': int(A.sum()), f'該日 {a} 平均': x[A].mean(), f'該日 {b} 平均': y[A].mean(),
                     '該日一起虧 實際': pab, '該日一起虧 若獨立': pa * pb,
                     '最差 5% 日同時發生（獨立＝5%）': (wa & wb).mean() / 0.05 * 0.05 / 0.05 * 0.05 if False else ((wa & wb).sum() / wa.sum()),
                     f'{a} 最差 5% 日 {b} 平均': y[wa].mean()})
    return f'\n## {nm}（{len(X):,} 日；大盤跌 >2% {int((X.大盤 <= -0.02).sum())} 日、多空點空方 {bear.reindex(X.index).mean():.0%}）\n' + pd.DataFrame(rows).set_index('組合').T.to_markdown(floatfmt='.3f')
for nm, (lo, hi) in PER.items():
    X = R.loc[lo:hi] if lo else R
    out.append(block(X, nm))
# 月與 250 日（框架裡的數學）
Mo = (1 + R).resample('ME').prod() - 1
out.append('\n## 月報酬：相關、最差 10% 月同時發生、各自虧損月一起虧')
rr = []
for a, b in PAIRS:
    x, y = Mo[a], Mo[b]; wa, wb = x <= x.quantile(.1), y <= y.quantile(.1)
    rr.append({'組合': f'{a} × {b}', '月相關': x.corr(y), '大盤月跌>5% 月相關': x[Mo.大盤 <= -.05].corr(y[Mo.大盤 <= -.05]),
               '最差 10% 月同時（獨立 10%）': (wa & wb).sum() / wa.sum(), '一起虧月 實際': ((x < 0) & (y < 0)).mean(), '一起虧月 若獨立': (x < 0).mean() * (y < 0).mean()})
out.append(pd.DataFrame(rr).set_index('組合').to_markdown(floatfmt='.3f'))
eq = (1 + R).cumprod(); r250 = eq / eq.shift(250) - 1; dd = eq / eq.cummax() - 1
out.append('\n## 框架的數學：滾動 250 日報酬 ≤ −10%／−20% 的機率、一起發生 vs 若獨立；以及同時處於回撤 ≥10%／≥15%')
rr = []
for a, b in PAIRS:
    for th in (-.10, -.20):
        x, y = (r250[a] <= th), (r250[b] <= th); ok = r250[[a, b]].notna().all(1)
        x, y = x[ok], y[ok]
        rr.append({'組合': f'{a} × {b}', '條件': f'250 日 ≤ {th:.0%}', f'P(甲)': x.mean(), 'P(乙)': y.mean(), '一起 實際': (x & y).mean(), '一起 若獨立': x.mean() * y.mean(),
                   '甲發生時乙也發生': (x & y).sum() / max(x.sum(), 1)})
    for th in (-.10, -.15):
        x, y = dd[a] <= th, dd[b] <= th
        rr.append({'組合': f'{a} × {b}', '條件': f'回撤 ≥ {-th:.0%}', 'P(甲)': x.mean(), 'P(乙)': y.mean(), '一起 實際': (x & y).mean(), '一起 若獨立': x.mean() * y.mean(),
                   '甲發生時乙也發生': (x & y).sum() / max(x.sum(), 1)})
out.append(pd.DataFrame(rr).to_markdown(index=False, floatfmt='.3f'))
# 大盤急跌事件：最差 10 個大盤 20 日
m20 = (1 + R.大盤).rolling(20).apply(np.prod, raw=True) - 1; ev = []
s = m20.copy()
for _ in range(10):
    t = s.idxmin(); lo_ = R.index.get_loc(t); a0 = R.index[max(0, lo_ - 19)]
    ev.append({'結束日': t.date(), '大盤 20 日': s.loc[t], **{k: (1 + R[k].loc[a0:t]).prod() - 1 for k in ('X1', 'T2', 'T1', '定版')}})
    s.loc[R.index[max(0, lo_ - 40)]:R.index[min(len(R) - 1, lo_ + 40)]] = np.nan
out.append('\n## 大盤最差 10 段 20 日（不重疊）各策略同期\n' + pd.DataFrame(ev).to_markdown(index=False, floatfmt='+.1%'))
txt = '\n'.join(out); print(txt); open(LAB / 'workbench/notes/out_regime/結果_壞日子相關.md', 'w').write(txt); R.to_pickle(LAB / 'cache/bad_day_R.pkl')
