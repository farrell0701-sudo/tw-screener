# M-451：x_dh5／x 持股中「斜率加速＋量增」（B）股票的下月表現。判準見 registry_M.md M-451。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base
import engine, full

END = pd.Timestamp('2024-12-31')


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    V = np.asarray(B.F['VALID'], bool); CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
    C = pd.DataFrame(np.where(V, Cf, np.nan)).ffill(); MA60 = C.rolling(60, min_periods=48).mean().to_numpy(); Cn = C.to_numpy(); del C
    AMT = np.asarray(B.F['AMT20'], np.float64); AV = pd.DataFrame(AMT).shift(20).rolling(100, min_periods=60).mean().to_numpy()
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    LU = np.asarray(B.get('LUL'), bool); U = np.asarray(B.get('U'), bool)
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    L = ['# M-451：X 持股中「斜率加速＋量增」（乖離 MA60 ≥ 50% 且量增 ≥ 2 倍）的下月表現（開盤口徑、超額相對 U 等權）\n']
    res = {}
    for spec in ('x_dh5', 'x'):
        sim = full.FullSim(engine.load_spec(spec), B); rd = [i for i in sim.rd if d[i] <= END and i + 1 < T]; rows = []
        for a, b in zip(rd[:-1], rd[1:]):
            c = sim.lists(a)
            if not len(c): continue
            e0, e1 = a + 1, b + 1; r = OAf[e1] / OA[e0] - 1
            bm = np.nanmean(np.clip(np.where(U[a] & np.isfinite(r), r, np.nan), -0.5, 0.5))
            for j in c:
                if not np.isfinite(OA[e0, j]) or LU[e0, j]: continue
                dev = Cn[a, j] / MA60[a, j] - 1; vr = AMT[a, j] / AV[a, j] if AV[a, j] > 0 else np.nan
                rows.append((d[a], bool(odd[j]), dev, vr, r[j] - bm, len(c)))
        D = pd.DataFrame(rows, columns=['t', 'odd', 'dev', 'vr', 'ex', 'n']).dropna(subset=['ex', 'dev'])
        D['B'] = (D.dev >= 0.5) & (D.vr >= 2)
        D['g'] = pd.cut(D.dev, [-np.inf, 0.2, 0.35, 0.5, np.inf], labels=['< 20%', '20%～35%', '35%～50%', '≥ 50%'], right=False)
        sets = {'探索：奇數 2005–15': D[D.odd & (D.t <= '2015-12-31')], '確認：偶數 2005–2024': D[~D.odd], '全部 2016–2024': D[D.t >= '2016-01-01']}
        L.append(f'\n# {spec}')
        for sn, S in sets.items():
            L += [f'\n## {sn}', '| 組 | 檔次 | 占名單 | 平均超額 | 中位數 | 左尾 ≤ −20% | 右尾 ≥ +30% |', '|---|---|---|---|---|---|---|']
            def row(lab, s): L.append(f'| {lab} | {len(s)} | {len(s) / len(S):.1%} | {s.ex.mean():+.2%} | {s.ex.median():+.2%} | {(s.ex <= -0.2).mean():.1%} | {(s.ex >= 0.3).mean():.1%} |')
            row('**B 斜率加速＋量增**', S[S.B]); row('其他', S[~S.B])
            for g in ['< 20%', '20%～35%', '35%～50%', '≥ 50%']: row(f'乖離 {g}', S[S.g == g])
            dm = S[S.B].ex.mean() - S[~S.B].ex.mean(); dl = (S[S.B].ex <= -0.2).mean() - (S[~S.B].ex <= -0.2).mean(); res[(spec, sn)] = (dm, dl)
            L.append(f'B − 其他：平均 {dm:+.2%}、左尾 {dl*100:+.1f}pt；B 對名單平均的貢獻差（B 占比 × 差）約 {len(S[S.B]) / len(S) * dm:+.2%}／月')
    k1, k2 = ('x_dh5', '探索：奇數 2005–15'), ('x_dh5', '確認：偶數 2005–2024')
    ok = all(res[k][0] <= -0.01 and res[k][1] >= 0.03 for k in (k1, k2))
    L.append(f"\n**判準（x_dh5）：{'提名「剔除 B」（L-186 結束後才可登記 L）' if ok else '不提名'}**（探索 {res[k1][0]:+.2%}／{res[k1][1]*100:+.1f}pt、確認 {res[k2][0]:+.2%}／{res[k2][1]*100:+.1f}pt）")
    return dict(summary='\n'.join(L) + '\n', headline=f"X 持股斜率加速：{'提名' if ok else '不提名'}", n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
