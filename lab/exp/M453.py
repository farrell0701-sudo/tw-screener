# M-453：營收＋價格＋籌碼 等權綜合分數（訊號層）。判準見 registry_M.md M-453。
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[1]
for p in ('kit', 'core', 'exp', 'data'): sys.path.insert(0, str(LAB / p))
from data import Base

END = pd.Timestamp('2024-11-24'); HS = (20, 60, 120)


def main():
    B = Base(); d = pd.DatetimeIndex(B.dates); T, N = len(d), B.N
    V = np.asarray(B.F['VALID'], bool); U = np.asarray(B.get('U'), bool) & V
    R4 = np.asarray(B.get('R4M'), np.float64); DH = np.asarray(B.get('DHC250'), np.float64)
    B4 = np.load(LAB / 'cache' / 'M244' / 'B4.npy', mmap_mode='r')
    CA = np.asarray(B.F['CA'], np.float64); Cf = np.asarray(B.get('CAff'), np.float64); af = np.where(CA > 0, Cf / CA, np.nan)
    OA = np.asarray(B.get('OA'), np.float64); OA = np.where(V & (OA > 0), OA * af, np.nan); OAf = pd.DataFrame(OA).ffill().to_numpy()
    odd = (pd.Series(B.sid).str[-1].astype(int) % 2 == 1).to_numpy()
    t0 = int(d.searchsorted(pd.Timestamp('2010-01-01'))); t1 = int(d.searchsorted(END, side='right')) - 121
    rows = []; cors = []
    for t in range(t0, t1, 5):
        jj = np.nonzero(U[t])[0]; f = pd.DataFrame({'r4': R4[t, jj], 'dh': DH[t, jj], 'nb4': -np.asarray(B4[t, jj], np.float64)})
        ok = f.notna().all(axis=1).to_numpy(); jj = jj[ok]; f = f[ok].reset_index(drop=True)
        if len(jj) < 200: continue
        pr = f.rank(pct=True); comp = pr.mean(axis=1); cors.append(f.rank().corr().to_numpy()[np.triu_indices(3, 1)])
        dec = np.ceil(comp.rank(pct=True) * 10).clip(1, 10).astype(int).to_numpy()
        top1 = {k: (pr[k].rank(pct=True) > 0.9).to_numpy() for k in ('r4', 'dh', 'nb4')}
        e0 = t + 1; row = {}
        ex = {}
        uu = U[t] & np.isfinite(OA[e0])
        for h in HS:
            r = np.clip(OAf[min(e0 + h, T - 1)] / OA[e0] - 1, -0.5, 0.5); bm = np.nanmean(r[uu]); ex[h] = r[jj] - bm
        rows.append(pd.DataFrame({'t': d[t], 'odd': odd[jj], 'dec': dec, 'tr4': top1['r4'], 'tdh': top1['dh'], 'tb4': top1['nb4'], **{f'e{h}': ex[h] for h in HS}}))
    D = pd.concat(rows, ignore_index=True).dropna(subset=['e60'])
    cm = np.nanmean(np.array(cors), axis=0)
    sets = {'探索：奇數 2010–15': D[D.odd & (D.t <= '2015-12-31')], '確認：偶數 2010–2024-11': D[~D.odd], '全部 2016–2024-11': D[D.t >= '2016-01-01']}
    L = ['# M-453：營收（R4）＋價格（距 250 日高）＋籌碼（散戶減少）等權綜合分數（開盤口徑、超額相對 U 等權；每 5 日取樣）\n',
         f'三因子平均排名相關：R4–DH {cm[0]:+.2f}、R4–散戶減少 {cm[1]:+.2f}、DH–散戶減少 {cm[2]:+.2f}\n']
    res = {}
    st = lambda s: (s.e60.mean(), (s.e60 <= -0.2).mean(), (s.e60 >= 0.3).mean())
    for sn, S in sets.items():
        L += [f'\n## {sn}', '| 組 | 筆數 | 20 日 | 60 日 | 120 日 | 60 日左尾 ≤ −20% | 60 日右尾 ≥ +30% |', '|---|---|---|---|---|---|---|']
        def row(lab, s): L.append(f'| {lab} | {len(s)} | {s.e20.mean():+.2%} | {s.e60.mean():+.2%} | {s.e120.mean():+.2%} | {(s.e60 <= -0.2).mean():.1%} | {(s.e60 >= 0.3).mean():.1%} |')
        row('全部 U', S)
        for k in range(10, 0, -1): row(f'綜合 第 {k} 十分位', S[S.dec == k])
        for c, lab in (('tr4', '單一 R4 最高十分位'), ('tdh', '單一 距高 最高十分位'), ('tb4', '單一 散戶減少 最高十分位')): row(lab, S[S[c]])
        top = S[S.dec == 10]; u = st(S); tp = st(top); best = max(S[S[c]].e60.mean() for c in ('tr4', 'tdh', 'tb4'))
        res[sn] = (tp[0] >= 0.015, tp[1] - u[1] <= 0.02, tp[0] >= best - 0.005, tp[0], tp[1] - u[1], tp[0] - best)
        L.append(f'判準：①最高十分位 60 日 {tp[0]:+.2%}（≥ +1.5%）{"✓" if res[sn][0] else "✗"}；②左尾 − U {(tp[1]-u[1])*100:+.1f}pt（≤ +2）{"✓" if res[sn][1] else "✗"}；③ − 最好單一因子 {tp[0]-best:+.2%}（≥ −0.5%）{"✓" if res[sn][2] else "✗"}')
    k1, k2 = '探索：奇數 2010–15', '確認：偶數 2010–2024-11'
    ok = all(all(res[k][:3]) for k in (k1, k2))
    L.append(f"\n**判準：{'通過（登記 L-194 獨立策略）' if ok else '不通過'}**")
    return dict(summary='\n'.join(L) + '\n', headline=f"多來源綜合分數：{'通過' if ok else '不通過'}", n_variants=0)


if __name__ == '__main__':
    print(main()['summary'])
