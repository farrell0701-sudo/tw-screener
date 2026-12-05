# M-452：T_ld 池內 B（斜率加速＋量增）與 X1 剔過熱／剔最陡的重疊與表現。判準見 registry_M.md M-452。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base

END = pd.Timestamp('2024-11-24'); HS = (20, 60, 120)


def prk(X, M):
    o = np.full(X.shape, np.nan)
    for t in range(X.shape[0]):
        m = M[t] & np.isfinite(X[t])
        if m.sum() > 1: o[t, m] = pd.Series(X[t, m]).rank(pct=True).to_numpy()
    return o


def main():
    B = Base(); d0 = pd.DatetimeIndex(B.dates); ts = int(d0.searchsorted(pd.Timestamp('2004-06-01'))); d = d0[ts:]; T, N = len(d), B.N
    cut = lambda a, dt=np.float32: np.asarray(a)[ts:].astype(dt)
    V = cut(B.F['VALID'], bool); CA = cut(B.F['CA']); Cf = cut(B.get('CAff')); af = np.where(CA > 0, Cf / CA, np.nan).astype(np.float32)
    C = pd.DataFrame(np.where(V, Cf, np.nan)).ffill(); MA60 = C.rolling(60, min_periods=48).mean().to_numpy(np.float32); Cn = C.to_numpy(np.float32); del C
    AMT = cut(B.F['AMT20']); AV = pd.DataFrame(AMT).shift(20).rolling(100, min_periods=60).mean().to_numpy(np.float32)
    U = cut(B.get('U'), bool) & V; pool = cut(B.get('pool'), bool) & V
    R20 = cut(B.F['R20']); S60 = cut(B.F['S60'])
    hot = np.nan_to_num(prk(R20, pool)) > 0.8; up5 = pool & (np.nan_to_num(S60, nan=-1.0) >= 0.05); steep = np.nan_to_num(prk(S60, up5)) > 0.8
    Bm = pool & (Cn / MA60 - 1 >= 0.5) & (AMT / AV >= 2); hs = pool & (hot | steep)
    OA = cut(B.get('OA')); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy(np.float32)
    ex = {}
    for h in HS:
        a = np.minimum(np.arange(T) + 1, T - 1); b = np.minimum(np.arange(T) + 1 + h, T - 1)
        r = np.clip(OAf[b] / OA[a] - 1, -0.5, 0.5); bm = np.nanmean(np.where(U & np.isfinite(r), r, np.nan), axis=1); ex[h] = (r - bm[:, None]).astype(np.float32); del r
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    t0 = int(d.searchsorted(pd.Timestamp('2005-01-01'))); t1 = int(d.searchsorted(END, side='right')) - 121
    tm = np.zeros(T, bool); tm[t0:t1] = True; tt = d.to_numpy()
    sets = {'探索：奇數 2005–15': (tm & (tt <= np.datetime64('2015-12-31')))[:, None] & odd[None, :], '確認：偶數 2005–2024-11': tm[:, None] & ~odd[None, :]}
    G = {'T_ld 池全部': pool, 'B（池內）': Bm, '非 B（池內）': pool & ~Bm, 'B ∩ 過熱或最陡（X1 已剔）': Bm & hs, 'B ∩ 都不是（X1 剔不掉）': Bm & ~hs,
         '過熱或最陡但非 B': hs & ~Bm, 'X1 候選非 B（剔除後）': pool & ~hs & ~Bm}
    L = ['# M-452：T_ld 池內 B（乖離 MA60 ≥ 50% 且量增 ≥ 2 倍）與 X1 剔過熱／剔最陡（開盤口徑、超額相對 U 等權）\n']; res = {}
    for sn, sm in sets.items():
        npool = (pool & sm).sum()
        L += [f'\n## {sn}', '| 組 | 筆數 | 占池 | 20 日 | 60 日 | 120 日 | 60 日左尾 ≤ −20% | 60 日右尾 ≥ +30% |', '|---|---|---|---|---|---|---|---|']
        for g, M in G.items():
            mk = M & sm; e = {h: ex[h][mk] for h in HS}; e60 = e[60][np.isfinite(e[60])]
            L.append(f'| {g} | {mk.sum()} | {mk.sum() / npool:.1%} | {np.nanmean(e[20]):+.2%} | {np.nanmean(e[60]):+.2%} | {np.nanmean(e[120]):+.2%} | {np.mean(e60 <= -0.2):.1%} | {np.mean(e60 >= 0.3):.1%} |')
            res[(sn, g)] = np.nanmean(e[60])
        cov = (Bm & hs & sm).sum() / max((Bm & sm).sum(), 1); res[(sn, 'cov')] = cov
        L.append(f'B 被 X1 既有剔過熱／剔最陡涵蓋的比例：{cov:.1%}')
    k = list(sets); covok = all(res[(s, 'cov')] >= 0.8 for s in k)
    extra = all(res[(s, 'B ∩ 都不是（X1 剔不掉）')] - res[(s, 'X1 候選非 B（剔除後）')] <= -0.01 for s in k)
    L.append(f"\n**判讀：{'X1 已實作此概念（涵蓋 ≥ 80%）' if covok else '涵蓋不足 80%'}；剩餘 B {'比 X1 候選差 ≥ 1%（可列補充剔除候選）' if extra else '沒有一致更差'}**")
    return dict(summary='\n'.join(L) + '\n', headline=f"T_ld 池 B 與 X1 剔除：{'已涵蓋' if covok else '涵蓋不足'}", n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
