# M-438B：M-438 改用隔日開盤進出場重算（執行面確認）。判準見 registry_M.md M-438B。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full
from M438 import G, END


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates)
    sim = full.FullSim(engine.load_spec('x_dh5'), B)
    V = np.asarray(B.F['VALID'], bool); C = pd.DataFrame(np.where(V, np.asarray(B.get('CAff'), np.float64), np.nan))
    prevmax = C.apply(lambda s: s.dropna().shift(1).rolling(250, min_periods=200).max().reindex(s.index)).ffill().to_numpy()
    c = C.to_numpy(); Cf = C.ffill().to_numpy()
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    LU = np.asarray(B.get('LUL'), bool)
    U = np.asarray(B.get('U'), bool); R4 = np.asarray(B.get('R4M'), np.float64)
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    rd = [i for i in sim.rd if d[i] <= END and i + 1 < len(d)]; rows = []; blk = []
    for a, b in zip(rd[:-1], rd[1:]):
        e0, e1 = a + 1, b + 1
        ur = U[a] & np.isfinite(R4[a]); rp = np.full(B.N, np.nan); rp[ur] = pd.Series(R4[a][ur]).rank(pct=True).to_numpy()
        pool = np.nonzero((rp > 0.9) & np.isfinite(c[a]) & np.isfinite(prevmax[a]))[0]
        uu = np.nonzero(U[a] & np.isfinite(OA[e0]))[0]
        r = OAf[e1] / OA[e0] - 1; ubm = np.nanmean(np.clip(r[uu], -0.9, 5))
        D = c[a, pool] / prevmax[a, pool] - 1; g = np.select([D > 0, D > -0.05, D > -0.10], [0, 1, 2], 3)
        for j, gg in zip(pool, g):
            gap = OA[e0, j] / c[a, j] - 1 if np.isfinite(OA[e0, j]) else np.nan
            blocked = bool(LU[e0, j]) or not np.isfinite(OA[e0, j]); blk.append((int(gg), blocked))
            if blocked: continue
            rows.append((d[a], int(gg), bool(odd[j]), r[j] - ubm, gap))
    R = pd.DataFrame(rows, columns=['t', 'g', 'odd', 'ex', 'gap']).dropna(); K = pd.DataFrame(blk, columns=['g', 'b'])
    sets = {'探索：奇數 2005–15': R[R.odd & (R.t <= '2015-12-31')], '確認：偶數 2005–24': R[~R.odd], '全部代碼 2016–24': R[R.t >= '2016-01-01'], '全部代碼 2005–24': R}
    L = [f'# M-438B：隔日開盤進場 → 下次換股隔日開盤出場的超額（相對 U 等權同口徑；{R.t.min():%Y-%m}～{R.t.max():%Y-%m}）\n',
         '隔日漲停鎖死或無開盤價而買不到的比例：' + '、'.join(f'{G[k].split()[0]} {K[K.g == k].b.mean():.1%}' for k in range(4)) + '\n']
    res = {}
    for nm, S in sets.items():
        L += [f'\n## {nm}', '| 組 | 檔次 | 隔日跳空平均 | 平均超額 | 中位數 | 左尾率（≤−20%） | 右尾率（≥+20%） |', '|---|---|---|---|---|---|---|']
        for k in range(4):
            s = S[S.g == k]
            L.append(f'| {G[k]} | {len(s)} | {s.gap.mean():+.2%} | {s.ex.mean():+.2%} | {s.ex.median():+.2%} | {(s.ex <= -0.2).mean():.1%} | {(s.ex >= 0.2).mean():.1%} |')
        res[nm] = S[S.g == 0].ex.mean() - S[S.g == 1].ex.mean(); L.append(f'G1 − G2 平均差：{res[nm]:+.2%}')
    ok = res['探索：奇數 2005–15'] >= 0.01 and res['確認：偶數 2005–24'] >= 0.01
    L.append(f"\n**判準：{'通過（L-190 執行）' if ok else '不通過（子方向結案、L-190 不執行）'}**")
    return dict(summary='\n'.join(L) + '\n', headline=f"開盤進場確認{'通過' if ok else '不通過'}", n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
