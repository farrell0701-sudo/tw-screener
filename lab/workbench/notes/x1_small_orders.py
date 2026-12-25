# 觀察 O-152：X1 主候選換股時，續抱股的小額調整占多少單、多少錢、多少最低手續費（只看下單，不看報酬；全部代碼、2005-01～2024-12-31）
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
for p in ('kit', 'core', 'exp', 'data', 'workbench'): sys.path.insert(0, str(LAB / p))
from M494 import setup; import full
d, B, X, dt, SUR, wb = setup(); i0, T = int(dt.searchsorted(pd.Timestamp('2005-01-01'))), int(dt.searchsorted(pd.Timestamp('2024-12-31'), side='right')); A = full.Account(X, 1.0, 0.0, np.random.default_rng(0)); prev = set(); R = []; n = 0
for i in range(i0, T):
    h0 = set(np.nonzero(A.sh > 0)[0].tolist()); e0 = A.eqp; A.step(i, i0); h1 = set(np.nonzero(A.sh > 0)[0].tolist())
    for z in A.log[n:]: R.append((dt[i].year, z[1], '續抱調整' if z[2] in h0 and z[2] in h1 else ('新買' if z[1] == '買' else '賣光'), z[3] * z[4] / e0))
    n = len(A.log)
D = pd.DataFrame(R, columns=['y', 'side', 'kind', 'w']); yr = 20; g = D.groupby('kind').w; print('每年筆數', (g.size() / yr).round(0).to_dict(), '；金額占總成交', (g.sum() / D.w.sum()).round(3).to_dict(), '；每年成交（買＋賣）倍數', round(D.w.sum() / yr, 1)); print('單筆占權益 中位／90% 分位：', {k: f'{v.median():.2%}／{v.quantile(.9):.2%}' for k, v in g})
for cap in (3e5, 1e6):
    for fmin in (20, 1):
        f = lambda q: np.maximum(fmin - q.w * cap * .00085, 0).sum() / yr / cap; print(f'帳戶 {cap / 1e4:.0f} 萬、每筆最低 {fmin} 元：多付手續費 {f(D):.2%}／年，其中續抱調整 {f(D[D.kind == "續抱調整"]):.2%}', end='；'); print('略過「小於 X% 權益」的續抱調整：', '、'.join(f'X={x}% 少 {((D.kind == "續抱調整") & (D.w < x / 100)).sum() / yr:.0f} 筆／年（金額占 {D.w[(D.kind == "續抱調整") & (D.w < x / 100)].sum() / D.w.sum():.1%}）剩 {f(D[~((D.kind == "續抱調整") & (D.w < x / 100))]):.2%}' for x in (.5, 1, 2)))
print('\n濾掉 <0.05% 權益的零頭（引擎補買的殘值，實際不會下單）'); D = D[D.w >= .0005]; g = D.groupby('kind').w; print('每年筆數', (g.size() / yr).round(0).to_dict(), '；金額占比', (g.sum() / D.w.sum()).round(3).to_dict(), '；單筆占權益中位', {k: f'{v.median():.2%}' for k, v in g})
for cap in (3e5, 1e6):
    f = lambda q: np.maximum(20 - q.w * cap * .00085, 0).sum() / yr / cap; print(f'帳戶 {cap / 1e4:.0f} 萬、最低 20 元：多付 {f(D):.2%}／年，其中續抱調整 {f(D[D.kind == "續抱調整"]):.2%}；略過小額續抱調整後：' + '、'.join(f'<{x}% 權益（少 {((D.kind == "續抱調整") & (D.w < x / 100)).sum() / yr:.0f} 筆、金額 {D.w[(D.kind == "續抱調整") & (D.w < x / 100)].sum() / D.w.sum():.1%}）剩 {f(D[~((D.kind == "續抱調整") & (D.w < x / 100))]):.2%}' for x in (.5, 1, 2)))
print('\n使用者確認（2026-12-26）：盤中零股單邊最低 1 元')
for cap in (1e5, 3e5, 1e6): amt = D.w * cap; print(f'帳戶 {cap / 1e4:.0f} 萬：碰到 1 元下限的單 {(amt * .00085 < 1).mean():.1%}（每單 < 1,176 元）、每年多付 {np.maximum(1 - amt * .00085, 0).sum() / yr:.1f} 元＝{np.maximum(1 - amt * .00085, 0).sum() / yr / cap:.4%}；略過 <1% 權益的續抱調整後再省 {np.maximum(1 - amt[(D.kind == "續抱調整") & (D.w < .01)] * .00085, 0).sum() / yr:.1f} 元')
