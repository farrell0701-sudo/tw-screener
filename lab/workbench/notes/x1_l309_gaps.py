# O-139：L-309 改良版的缺漏健檢——只看名單與權重，不看任何報酬；全部代碼、2005-01～2024-12-31（與 M-495 同範圍），2025 年以後不看。
# ①高波動時期整體曝險有沒有降 ②缺值造成的剔除 ③年換手（L-309 必報、漏報）④小帳戶最低手續費
import sys, io, contextlib
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
from M494 import setup, score, weak

d, B, X, dt, SUR, wb = setup()
with contextlib.redirect_stdout(io.StringIO()): AT = np.asarray(wb.f('atrp', n=20).a)
P, Q, pv = [], [], {}; NM = ('現行', '改良', '只剔弱', '只波動')
for t in [t for t in X.rd if pd.Timestamp('2005-01-01') <= dt[t] <= pd.Timestamp('2024-12-31')]:
    c = X.lists(t); a, b = score(X, dt, SUR, t, c); wk = weak(a, b); na = ~np.isfinite(SUR[t, c]); at = np.clip(np.nan_to_num(AT[t], nan=.03), .008, None)
    vol = lambda j: np.minimum((k := np.minimum(1, .025 / at[j])) / k.sum() * min(1, len(j) / 10), .125) if len(j) else np.zeros(0)
    eq = lambda j: np.full(len(j), 1 / max(len(j), 10)); g = c[~wk]
    S = dict(zip(NM, ((c, eq(c)), (g, vol(g)), (g, eq(g)), (c, vol(c)))))
    P.append(dict(y=dt[t].year, n=len(c), n1=len(g), wk=wk.sum(), nawk=(wk & na).sum(), med=np.median(at[c]) if len(c) else np.nan, **{f'e_{v}': S[v][1].sum() for v in NM}, **{f'r_{v}': (S[v][1] * at[S[v][0]]).sum() for v in NM}, cap=(vol(g) >= .125 - 1e-9).sum()))
    for v in NM:
        cur = dict(zip(S[v][0].tolist(), S[v][1])); old = pv.get(v, {})
        Q += [(dt[t].year, v, cur.get(q, 0) - old.get(q, 0), q in cur and q in old) for q in set(cur) | set(old) if abs(cur.get(q, 0) - old.get(q, 0)) > 1e-9]; pv[v] = cur
P, Q = pd.DataFrame(P), pd.DataFrame(Q, columns=['y', 'v', 'dw', 'keep'])
P['g'] = pd.qcut(P.med, 5, labels=False); print('月數', len(P), '名單中位', P.n.median(), '→', P.n1.median(), '名單<4 檔月數', (P.n < 4).sum())
print('\n① 依「名單 ATR 中位數」分 5 組（4＝最波動）：ATR 中位 %、檔數、目標曝險 %、組合波動（Σ權重×ATR，%）')
G = P.groupby('g').mean(numeric_only=True); print((G[['med'] + [f'e_{v}' for v in NM] + [f'r_{v}' for v in NM]] * 100).round(2).join(G[['n', 'n1']].round(1)).to_string())
for v in NM: print(v, '曝險與名單 ATR 相關', round(P.med.corr(P[f'e_{v}'], method='spearman'), 2))
F = P[P.n1 >= 10]; print('剔弱後 ≥10 檔的月份', len(F), '改良版平均曝險', round(F['e_改良'].mean() * 100, 1), '最低', round(F['e_改良'].min() * 100, 1), '；其中最波動 1/5：', round(F[F.g == 4]['e_改良'].mean() * 100, 1), '（', (F.g == 4).sum(), '個月）')
print('分段曝險 %', (P.groupby(pd.cut(P.y, [2004, 2015, 2020, 2024]))[[f'e_{v}' for v in NM]].mean() * 100).round(1).to_string())
print('\n② 剔除總數', P.wk.sum(), '其中年增驚喜缺值', P.nawk.sum(), f'（{P.nawk.sum() / P.wk.sum():.1%}）')
yr = P.y.nunique(); print('\n③ 年換手（賣出，目標對目標，占權益倍數）與每年筆數'); 
for v in NM: q = Q[Q.v == v]; print(f'{v}: 賣出 {-q.dw[q.dw < 0].sum() / yr:.1f} 倍／年、{len(q) / yr:.0f} 筆／年、續抱微調 {q.keep.mean():.0%} 的筆數')
print('\n④ 單筆手續費最低 20 元時（正常 0.085%，低於 23,529 元的單就碰到下限）')
for cap in (3e5, 1e6, 3e6):
    for v in ('現行', '改良'):
        q = Q[Q.v == v]; amt = q.dw.abs() * cap; ex = np.maximum(20 - amt * .00085, 0); print(f'帳戶 {cap / 1e4:.0f} 萬 {v}: 碰下限 {(amt < 20 / .00085).mean():.0%} 的筆數、多付 {ex.sum() / yr / cap:.2%}／年；中位單筆 {amt.median():,.0f} 元')
