# M-438：營收股池內「突破前 250 日高點」vs 貼近高點。判準見 registry_M.md M-438。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full

END = pd.Timestamp('2024-12-31')
G = ['G1 突破（D>0）', 'G2 0～−5%', 'G3 −5～−10%', 'G4 ≤−10%']


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates)
    sim = full.FullSim(engine.load_spec('x_dh5'), B)
    V = np.asarray(B.F['VALID'], bool); C = pd.DataFrame(np.where(V, np.asarray(B.get('CAff'), np.float64), np.nan))
    prevmax = C.apply(lambda s: s.dropna().shift(1).rolling(250, min_periods=200).max().reindex(s.index)).ffill().to_numpy()
    Cf = C.ffill().to_numpy(); c = C.to_numpy()
    U = np.asarray(B.get('U'), bool); R4 = np.asarray(B.get('R4M'), np.float64); WR = np.asarray(B.get('WR50'), np.float64)
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    rd = [i for i in sim.rd if d[i] <= END]; rows = []
    for a, b in zip(rd[:-1], rd[1:]):
        ur = U[a] & np.isfinite(R4[a]); rp = np.full(B.N, np.nan); rp[ur] = pd.Series(R4[a][ur]).rank(pct=True).to_numpy()
        pool = np.nonzero((rp > 0.9) & np.isfinite(c[a]) & np.isfinite(prevmax[a]))[0]
        uu = np.nonzero(U[a] & np.isfinite(c[a]))[0]
        r_all = Cf[b] / c[a] - 1; ubm = np.nanmean(np.clip(r_all[uu], -0.9, 5))
        D = c[a, pool] / prevmax[a, pool] - 1
        g = np.select([D > 0, D > -0.05, D > -0.10], [0, 1, 2], 3)
        for j, gg, dist in zip(pool, g, D):
            rows.append((d[a], int(gg), bool(odd[j]), r_all[j] - ubm, WR[a, j] < 20))
    R = pd.DataFrame(rows, columns=['t', 'g', 'odd', 'ex', 'wr']).dropna()
    sets = {'探索：奇數 2005–15': R[R.odd & (R.t <= '2015-12-31')], '確認：偶數 2005–24': R[~R.odd],
            '全部代碼 2016–24': R[R.t >= '2016-01-01'], '全部代碼 2005–24': R}
    L = [f'# M-438：營收股池（U 內上月 R4 前 10%）依距前 250 日高點分組，下次換股前超額（相對 U 等權；{R.t.min():%Y-%m}～{R.t.max():%Y-%m}）\n']
    for nm, S in sets.items():
        L += [f'\n## {nm}', '| 組 | 檔次 | 平均超額 | 中位數 | 左尾率（≤−20%） | 右尾率（≥+20%） | W%R50<20 占比 |', '|---|---|---|---|---|---|---|']
        for k in range(4):
            s = S[S.g == k]
            L.append(f'| {G[k]} | {len(s)} | {s.ex.mean():+.2%} | {s.ex.median():+.2%} | {(s.ex <= -0.2).mean():.1%} | {(s.ex >= 0.2).mean():.1%} | {s.wr.mean():.0%} |')
        d12 = S[S.g == 0].ex.mean() - S[S.g == 1].ex.mean()
        L.append(f'G1 − G2 平均差：{d12:+.2%}')
    return dict(summary='\n'.join(L) + '\n', headline='突破 250 日高 vs 貼近高點', n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
